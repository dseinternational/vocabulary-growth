#!/usr/bin/env bash
# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Run a refit campaign on a dedicated Linux VM, resumably, from a checkout pinned
# at a fits/YYYY-MM-DD tag. Read docs/runbooks/vm-refit.md first.
#
#   scripts/vm/campaign.sh plan [STAGE...]     list every step, whether it is done, and deferred work
#   scripts/vm/campaign.sh run STAGE...        run stages in order, in the foreground
#   scripts/vm/campaign.sh launch STAGE...     the same, detached into its own systemd scope
#   scripts/vm/campaign.sh status              the campaign log's tail and the failed steps
#
# The schedule follows the reporting plan of 12 December 2026
# (docs/models/reporting-plan.md, #415). Stages, in the order they assume one
# another:
#   A  refit the nine publication-scope models
#   B  refit VG10 for the named data and prior checks only
#   C  data, fallback and selected VG10 arms, the VG20, VG24 and VG25 arms,
#      the VG25 wave-forward score and recovery for the DS models, VG11 and VG12
#   D  the remaining scheduled arms of the nine, recovery for VG21, VG23 and VG26,
#      the Gompertz comparison (#330) and the TD held-out k-fold (#240)
#   P  substantive comparisons, the us_03 profile against VG20, robustness
#      matrices for the scheduled arms, re-renders of the model pages that read
#      them, figure sync (--allow-caveats) and the report-book render.
#      Uploads and publishes nothing; publication is the study owner's call.
# The DEFERRED_* lists below record what the plan leaves out, and `plan` prints
# them. The full programme is in the fits/2026-12-07 tag's copy of this script.
#
# Successful steps are skipped on rerun: success leaves <step>.ok under the state
# directory and a rerun skips it, so `run` after an interruption resumes. A
# failed step leaves <step>.failed and its log; delete nothing to retry, just
# rerun. Stage P checks the pages, figure cache and report on every pass.
# Steps are keyed to the tag, so a new tag starts a new campaign.

set -uo pipefail

die() { echo "campaign: $*" >&2; exit 1; }

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SELF=$REPO/scripts/vm/campaign.sh  # absolute, because the script changes directory below
ENV_FILE=${VG_VM_ENV:-$HOME/.config/vocabulary-growth/vm.env}
[[ -f $ENV_FILE ]] || die "no $ENV_FILE; run scripts/vm/bootstrap.sh first"
# shellcheck source=/dev/null
source "$ENV_FILE"
: "${DSE_VOCAB_GROWTH_OUTPUT_DIR:?vm.env must set DSE_VOCAB_GROWTH_OUTPUT_DIR}"
export DSE_VOCAB_GROWTH_OUTPUT_DIR PYTHONUTF8=1 PYTHONUNBUFFERED=1
# A trace tier set in the environment would silently override `full`, and
# recovery scoring, plot regeneration and LOSO all refuse a reduced trace.
unset DSE_VOCAB_GROWTH_TRACE_PERSISTENCE

cd "$REPO" || die "cannot enter $REPO"
TAG=$(git describe --tags --exact-match --match 'fits/*' HEAD 2>/dev/null) \
    || die "HEAD is not at a fits/* tag; a campaign runs only from a pinned checkout"
OUT=$DSE_VOCAB_GROWTH_OUTPUT_DIR
[[ $OUT != *[[:space:]]* ]] || die "the output root may not contain a space: $OUT"
STATE="$OUT/campaign/${TAG//\//-}"
POOL=${VG_POOL:-5}               # concurrent DS fits: chains (6) x POOL <= physical cores
MIN_FREE_GB=${VG_MIN_FREE_GB:-24}  # hold a pooled launch below this much available memory

PY=(uv run --locked python)
DRIVER=(pwsh -NoProfile -File scripts/run_replication.ps1 -Config rep -OutputDir "$OUT"
        -ReplaceModelOfRecord -RenderOnFit -NoCompare -NoRender -NoUpload)

log() { mkdir -p "$STATE"; printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$STATE/campaign.log"; }

require_clean() {
    [[ -z $(git status --porcelain --untracked-files=normal) ]] \
        || die "the checkout is dirty; fits would record dirty provenance and could not be published"
}

# step NAME COMMAND...: run once; success leaves NAME.ok and is skipped on rerun.
step() {
    local name=$1; shift
    case $name in
        P-render-*|P-sync|P-prepare-figures)
            [[ ${PLAN_ONLY:-0} == 1 ]] || rm -f "$STATE/$name.ok" ;;
        *) if [[ -f $STATE/$name.ok ]]; then log "SKIP  $name"; return 0; fi ;;
    esac
    if [[ ${PLAN_ONLY:-0} == 1 ]]; then echo "todo  $name :: $*"; return 0; fi
    require_clean
    log "START $name :: $*"
    local start=$SECONDS rc=0
    "$@" >"$STATE/logs/$name.log" 2>&1 || rc=$?
    if (( rc == 0 )); then
        touch "$STATE/$name.ok"; rm -f "$STATE/$name.failed"
        log "OK    $name ($(( SECONDS - start ))s)"
    else
        echo "$rc" >"$STATE/$name.failed"
        log "FAIL  $name rc=$rc ($(( SECONDS - start ))s) -- $STATE/logs/$name.log"
    fi
    return "$rc"
}

free_gb() { awk '/MemAvailable/ { printf "%d", $2 / 1048576 }' /proc/meminfo; }

# pool WIDTH SPEC...: run steps WIDTH at a time. A SPEC is "name::command words";
# no argument may contain a space. Pooled fits pin the BLAS/OpenMP pools to one
# thread each, as run_replication.ps1 does, because every fit already runs its
# chains in parallel.
pool() {
    local width=$1 spec missing=0; shift
    for spec in "$@"; do
        if [[ ${PLAN_ONLY:-0} == 1 ]]; then step "${spec%%::*}" ${spec#*::}; continue; fi
        while (( $(jobs -rp | wc -l) >= width )) \
              || { (( $(jobs -rp | wc -l) > 0 )) && (( $(free_gb) < MIN_FREE_GB )); }; do
            sleep 30
        done
        (
            export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
            step "${spec%%::*}" ${spec#*::}
        ) &
        sleep 10  # stagger compilation and the read-only DuckDB opens
    done
    wait
    for spec in "$@"; do [[ -f $STATE/${spec%%::*}.ok ]] || missing=1; done
    return "$missing"
}

# serial SPEC...: run steps one at a time, continuing past a failure.
serial() {
    local spec missing=0
    for spec in "$@"; do step "${spec%%::*}" ${spec#*::} || missing=1; done
    return "$missing"
}

# arms TAG WIDTH "model variant"...: one sensitivity fit per arm at rep.
arms() {
    local tag=$1 width=$2 entry; shift 2
    local specs=()
    for entry in "$@"; do
        read -r model variant <<<"$entry"
        specs+=("$tag-arm-$model-$variant::${PY[*]} scripts/fit_sensitivity.py $model $variant --config rep")
    done
    if (( width > 1 )); then pool "$width" "${specs[@]}"; else serial "${specs[@]}"; fi
}

# ---------------------------------------------------------------------------
# The arm lists. tests/test_vm_campaign.py checks every "model variant" pair
# below against the sensitivity registry, so a renamed arm fails CI rather than
# a step two days into a campaign. Every registered arm is either scheduled
# here or deferred below.
# ---------------------------------------------------------------------------

# Stage C, Down syndrome: the data-handling and fallback arms of the reporting
# models, VG10's named data and prior checks (full-refit runbook, "Required
# data-handling sensitivities"), and every arm of VG20, VG24 and VG25. VG20
# #289 task 3.6, VG24 #415 item 2.3, VG25 #297 check 5.
C_DS_ARMS=(
    "vg10 us01-masked-production-reinstated" "vg10 dse-native-only" "vg10 u-anchor-broad"
    "vg15 us01-masked-production-reinstated" "vg15 dse-native-only"
    "vg15 ie02-comprehension-masked" "vg15 paired-only" "vg15 fallback-dispersion"
    "vg15 marginal-moments"
    "vg20 ie02-comprehension-masked" "vg20 paired-only" "vg20 fallback-dispersion"
    "vg20 marginal-moments" "vg20 kappa-anchor-24-48" "vg20 kappa-floor-generic"
    "vg20 kappa-pre-promotion"
    "vg24 dse-native-only" "vg24 us01-masked-production-reinstated"
    "vg24 ie02-comprehension-masked" "vg24 eta-flat" "vg24 eta-tight"
    "vg25 sign-lag-clip" "vg25 sign-lag-in-cells" "vg25 sign-lag-population"
    "vg25 sign-lag-gap-12" "vg25 sign-lag-same-form" "vg25 sign-lag-uk07-marginal"
    "vg25 no-ie02" "vg25 no-uk05" "vg25 beta-sign-tight" "vg25 beta-sign-wide"
)

# Stage C, typically developing: the arm #289 task 4.8 recovers.
C_TD_ARMS=("vg12 free-scales")

# Stage D, Down syndrome: VG15's remaining arms.
D_DS_ARMS=(
    "vg15 q-broad" "vg15 etasign-wide" "vg15 etasign-narrow" "vg15 ellsign-beta33"
    "vg15 ellsign-short" "vg15 sign-peak-lo" "vg15 sign-peak-hi"
    "vg15 sign-peak-age-uniform" "vg15 sign-peak-age-early" "vg15 sign-peak-age-late"
    "vg15 sign-old-hi" "vg15 sign-include-uk01" "vg15 kappa-broadfloor" "vg15 tau-wide"
    "vg15 sign-study-only" "vg15 us01-implausible-reinstated" "vg15 psi-neutral"
    "vg15 psi-broad" "vg15 psi-strong" "vg15 tau-psi-narrow" "vg15 tau-psi-wide"
    "vg15 psi-drop-es01" "vg15 psi-drop-uk07" "vg15 conc-broad" "vg15 conc-lo"
    "vg15 conc-hi"
)

# Stage D, typically developing: the arms of the five TD models (#240),
# strictly serial. DEFERRED_GATE_ARMS lists the three left out.
D_TD_ARMS=(
    "vg11 tau-wide" "vg11 tau-narrow" "vg11 single-admin" "vg11 anchor-broad"
    "vg11 eta-wide" "vg11 no-study-threshold" "vg11 study-age-slopes"
    "vg12 single-admin" "vg12 lo-anchor-broad" "vg12 hi-anchor-broad" "vg12 eta-narrow"
    "vg12 no-study-threshold" "vg12 study-age-slopes"
    "vg21 vague-anchors" "vg21 no-study-threshold" "vg21 study-age-slopes"
    "vg21 eta-q-wide" "vg21 single-admin"
    "vg23 eta-flat" "vg23 no-study-threshold" "vg23 study-age-slopes" "vg23 eta-q-wide"
    "vg26 no-study-threshold" "vg26 study-age-slopes" "vg26 eta-q-wide"
    "vg26 single-admin" "vg26 vague-anchors"
)

# ---------------------------------------------------------------------------
# Work the reporting plan of 12 December 2026 leaves out of this campaign.
# A deferred model gets no fit, arms, recovery, comparison or page render.
# Its definitions, templates and archived outputs stay in the repository.
# ---------------------------------------------------------------------------

# Historical replication only: no routine refits, recovery, arms or reports.
DEFERRED_HISTORICAL=(vg01 vg02 vg03 vg04 vg05 vg07 vg08 vg09 vg14)
# Comparators fitted only for a recorded question; none is recorded for this
# cycle. VG19 reassesses the 72-month limit, VG22 reopens the rate comparison
# and VG13 is the superseded 8-18-month joint reference.
DEFERRED_COMPARATORS=(vg13 vg19 vg22)
# A separate investigation outside the submission: VG16's arms, forward score
# and `corr` recovery cells (#415 item 1.5, #289 tasks 3.7-3.10).
DEFERRED_SEPARATE=(vg16)
# Arms of a scheduled model that the plan leaves out. A VG10 arm measures
# dependence in VG10 alone, so only its named data and prior checks run.
DEFERRED_ARMS=(
    "vg10 q-broad" "vg10 q-wider" "vg10 kappa-broadfloor" "vg10 kappa-flat"
    "vg10 kappa-const" "vg10 tau-wide" "vg10 tau-narrow" "vg10 no-subject"
    "vg10 us01-implausible-reinstated" "vg10 ie02-comprehension-masked"
    "vg10 eta-u-narrow" "vg10 clamp-both" "vg10 a1-tau-age-varying"
    "vg10 paired-only" "vg10 fallback-dispersion" "vg10 marginal-moments"
)
# Arms that the convergence gate refuses however well they sample: it cannot
# assess their constant concentration slope (#434).
DEFERRED_GATE_ARMS=("vg11 a1-tau-age-varying" "vg12 a1-tau-age-varying" "vg21 a1-tau-age-varying")

deferred() {
    local model entry
    for model in "${DEFERRED_HISTORICAL[@]}"; do
        echo "deferred  $model :: historical replication only"
    done
    for model in "${DEFERRED_COMPARATORS[@]}"; do
        echo "deferred  $model :: comparator, fitted only for a recorded question"
    done
    for model in "${DEFERRED_SEPARATE[@]}"; do
        echo "deferred  $model :: separate investigation, outside the submission"
    done
    for entry in "${DEFERRED_ARMS[@]}"; do
        echo "deferred  arm $entry :: VG10 keeps only the named data and prior checks"
    done
    for entry in "${DEFERRED_GATE_ARMS[@]}"; do
        echo "deferred  arm $entry :: cannot pass the convergence gate (#434)"
    done
}

# sens_spec MODEL: stage P's robustness-matrix step for MODEL. A model with
# deferred arms names its scheduled arms, so its matrix does not list the
# deferred ones as unfitted.
sens_spec() {
    local model=$1 entry m v args=""
    for entry in "${DEFERRED_ARMS[@]}" "${DEFERRED_GATE_ARMS[@]}"; do
        [[ ${entry%% *} == "$model" ]] || continue
        for entry in "${C_DS_ARMS[@]}" "${C_TD_ARMS[@]}" "${D_DS_ARMS[@]}" "${D_TD_ARMS[@]}"; do
            read -r m v <<<"$entry"
            [[ $m == "$model" ]] && args+=" --variant $v"
        done
        break
    done
    echo "P-sens-$model::${PY[*]} scripts/compare_sensitivity.py $model$args"
}

REC=("${PY[*]} scripts/fit_recovery.py")

stage_A() {
    # The four DS publication models four-wide, then the TD five strictly alone.
    serial "A-fit-ds::${DRIVER[*]} -MaxParallel 4 -Models vg15,vg20,vg24,vg25" \
           "A-fit-td::${DRIVER[*]} -MaxParallel 1 -Models vg11,vg12,vg21,vg23,vg26"
}

stage_B() {
    # VG10 is the comparator for the data rules and the u-anchor prior check
    # that VG20 does not yet register (full-refit runbook).
    serial "B-fit-ds::${DRIVER[*]} -MaxParallel 1 -Models vg10"
}

stage_C() {
    local rc=0
    arms C "$POOL" "${C_DS_ARMS[@]}" || rc=1
    # Sequential validation for VG25 (#297).
    serial "C-wave-forward-vg25::${PY[*]} scripts/wave_forward_score.py --model vg25 --config rep" || rc=1
    # Recovery, Down syndrome, three cells at a time. VG20 scores total spread
    # (#289 4.8/4.12). VG15's only recovery predates us_03 (notes/202609031825).
    # VG24, the model of record for rho_sign_q, had never been recovered
    # (#415 2.2); its independent cell asks whether the fit reports a
    # correlation the truth does not hold. VG25's designed cells separate a lag
    # from a correlation (#297 check 4).
    pool 3 \
        "C-rec-vg15::${REC[*]} vg15 --config rep --replicates 3" \
        "C-rec-vg20::${REC[*]} vg20 --config rep --replicates 3" \
        "C-rec-vg24::${REC[*]} vg24 --config rep --replicates 3" \
        "C-rec-vg24-rho0::${REC[*]} vg24 --config rep --replicates 3 --set-truth subject_re=independent" \
        "C-rec-vg25::${REC[*]} vg25 --config rep --replicates 3" \
        "C-rec-vg25-beta0::${REC[*]} vg25 --config rep --replicates 3 --set-truth beta_sign_lag=0" \
        "C-rec-vg25-rho0::${REC[*]} vg25 --config rep --replicates 3 --set-truth subject_re=independent" \
        || rc=1
    # Typically developing, alone on the machine: #289 task 4.8.
    arms C 1 "${C_TD_ARMS[@]}" || rc=1
    serial "C-rec-vg11::${REC[*]} vg11 --config rep --replicates 3" \
           "C-rec-vg12::${REC[*]} vg12 --config rep --replicates 3" \
           "C-rec-vg12-free-scales::${REC[*]} vg12 --variant free-scales --config rep --replicates 3" || rc=1
    return "$rc"
}

stage_D() {
    local rc=0
    arms D "$POOL" "${D_DS_ARMS[@]}" || rc=1
    arms D 1 "${D_TD_ARMS[@]}" || rc=1
    # VG21 and VG23 have never been recovered (#289 task 3.3); VG26, an
    # unclassified publication-scope candidate, joins them (#415 item 2.4).
    serial "D-rec-vg21::${REC[*]} vg21 --config rep --replicates 3" \
           "D-rec-vg23::${REC[*]} vg23 --config rep --replicates 3" \
           "D-rec-vg26::${REC[*]} vg26 --config rep --replicates 3" || rc=1
    # The Gompertz mean-function comparison (#330), at test tier as the issue specifies.
    local G="${PY[*]} scripts/experiments/gompertz_mean_arm.py"
    serial "D-gompertz-vg20-baseline::$G fit vg20 baseline --config test" \
           "D-gompertz-vg20-gompertz::$G fit vg20 gompertz --config test" \
           "D-gompertz-vg20-flexible::$G --ratio-mean flexible fit vg20 gompertz --config test" \
           "D-gompertz-vg12-baseline::$G fit vg12 baseline --config test" \
           "D-gompertz-vg12-gompertz::$G fit vg12 gompertz --config test" \
           "D-gompertz-vg11-baseline::$G fit vg11 baseline --config test" \
           "D-gompertz-vg11-gompertz::$G fit vg11 gompertz --config test" \
           "D-gompertz-compare::$G compare --config test" \
           "D-gompertz-compare-flexible::$G --ratio-mean flexible compare --curves vg20 --config test" \
           "D-gompertz-loso::$G loso --config test --folds 5" || rc=1
    # The typically developing held-out k-fold (#240), serially; about 100 hours.
    local K="${PY[*]} scripts/kfold_loso.py"
    serial "D-kfold-vg12-subject::$K --models VG12 --holdout-unit subject --folds 5 --config rep-lite --suffix _vg12" \
           "D-kfold-vg12-study::$K --models VG12 --holdout-unit study --config rep-lite --suffix _vg12" \
           "D-kfold-vg11-subject::$K --models VG11 --holdout-unit subject --folds 5 --config rep-lite --suffix _vg11" \
           "D-kfold-vg11-study::$K --models VG11 --holdout-unit study --config rep-lite --suffix _vg11" \
           "D-kfold-vg23-subject::$K --models VG23 --holdout-unit subject --folds 5 --config rep-lite --suffix _vg23" \
           "D-kfold-vg23-study::$K --models VG23 --holdout-unit study --config rep-lite --suffix _vg23" \
           "D-kfold-vg21-vg26-subject::$K --models VG21,VG26 --holdout-unit subject --folds 5 --config rep-lite --suffix _vg21_vg26" \
           "D-kfold-vg21-vg26-study::$K --models VG21,VG26 --holdout-unit study --config rep-lite --suffix _vg21_vg26" || rc=1
    return "$rc"
}

stage_P() {
    # The substantive comparisons and the robustness matrices for the scheduled
    # arms. compare_ds_td_re's comprehension token is the matched-comprehension
    # comparison that the deprecated compare_ds_td, compare_ds_td_latency and
    # compare_ds_td_q_overlap shims reran. loo_compare, loso_compare and
    # compare_models read deferred historical fits; run them separately for a
    # deliberate replication (run_replication.ps1 -HistoricalCompare).
    # kfold_loso's DS run refits per fold and belongs to a deliberate decision,
    # not to this stage. Nothing here uploads.
    local specs=() script model bands
    for script in compare_ds_td_trajectories compare_ds_td_expressive \
                  subject_effect_correlation pool_descriptives compare_matched_designs; do
        specs+=("P-cmp-$script::${PY[*]} scripts/$script.py")
    done
    specs+=("P-cmp-compare_ds_td_re::${PY[*]} scripts/compare_ds_td_re.py spoken understood comprehension"
            "P-cmp-prior_vs_posterior::${PY[*]} scripts/prior_vs_posterior.py --table --model vg20 --model vg15")
    # us_03's comprehension offset from VG20's population curve by month, age
    # band and visit (#289 task 2.3, #415 items 2.5 and 2.8). VG20 is fitted to
    # us_03, so this describes the fit and is not #288's held-out score. The
    # study's expressive count is spoken and signed words together, so nothing
    # here scores it as speech. The bandings are #288's.
    bands="--bands 17-19,20-25,29-32,33-35 --bands 17-19,20-25,29-35 --bands 17-25,29-35"
    bands+=" --bands 17-19,20-23,24-31,32-35 --bands 18-19,20-20,21-25,29-33,34-35"
    specs+=("P-cmp-us_03-profile::${PY[*]} scripts/predict_new_study_checks.py --label us_03-in-sample profile --in-sample --study us_03 --frame data/vocab_data_us_03.csv --models vg20 --max-age 36 $bands")
    for model in vg10 vg11 vg12 vg15 vg20 vg21 vg23 vg24 vg25 vg26; do
        specs+=("$(sens_spec "$model")")
    done
    # Re-render the model pages that show recovery or robustness tables. Stage A
    # rendered them before stages C, D and P wrote those tables, and the render
    # checkpoint follows the files a page reads. These steps run on every pass:
    # a table written by a retried step after a page's first re-render would
    # otherwise never reach it, and the checkpoint skips a page whose inputs are
    # unchanged that day. Pages of deferred models have no fit to render.
    for model in vg10 vg11 vg12 vg15 vg20 vg21 vg24 vg26; do
        specs+=("P-render-$model::${PY[*]} scripts/fit_model.py $model --config rep --render-only")
    done
    serial "${specs[@]}" || return 1
    step P-sync "${PY[@]}" scripts/sync_report_figures.py --config rep --allow-caveats || return 1
    step P-prepare-figures "${PY[@]}" scripts/prepare_report_figures.py || return 1
    step P-render-report "${PY[@]}" scripts/render_reports.py docs/report
}

usage() { sed -n '5,27p' "$SELF" | sed 's/^# \{0,1\}//'; exit 2; }

run_stages() {
    local stage rc=0
    for stage in "$@"; do
        [[ $stage =~ ^[ABCDP]$ ]] || die "unknown stage $stage"
        log "===== stage $stage ($TAG) ====="
        if "stage_$stage"; then
            log "===== stage $stage complete ====="
        else
            rc=1
            log "===== stage $stage finished with failed steps ====="
        fi
    done
    return "$rc"
}

command=${1:-}; shift || true
mkdir -p "$STATE/logs"
case $command in
    plan)
        PLAN_ONLY=1
        for stage in "${@:-A B C D P}"; do for s in $stage; do echo "== stage $s"; "stage_$s"; done; done
        echo "== deferred by the reporting plan of 12 December 2026"
        deferred
        ;;
    run)
        (( $# )) || usage
        run_stages "$@"
        ;;
    launch)
        (( $# )) || usage
        # Separate the campaign from the login session and sibling process groups.
        # This limits some OOM failure effects but cannot prevent the kernel
        # from selecting a process in this campaign when memory runs out.
        unit="vg-campaign-$(date -u +%Y%m%dT%H%M%S)"
        setsid nohup systemd-run --user --scope --collect --unit="$unit" -p OOMPolicy=continue \
            -- "$SELF" run "$@" >"$STATE/launch-$unit.out" 2>&1 </dev/null &
        pid=$!
        sleep 2
        if ! kill -0 "$pid" 2>/dev/null && ! wait "$pid"; then
            die "$unit stopped at once; read $STATE/launch-$unit.out"
        fi
        echo "launched $unit; follow: tail -f $STATE/campaign.log"
        ;;
    status)
        tail -n 30 "$STATE/campaign.log" 2>/dev/null || echo "no campaign log yet"
        echo "-- done: $(find "$STATE" -maxdepth 1 -name '*.ok' | wc -l), failed:"
        find "$STATE" -maxdepth 1 -name '*.failed' -printf '   %f\n' | sed 's/\.failed$//'
        ;;
    *) usage ;;
esac
