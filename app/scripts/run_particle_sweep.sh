#!/bin/bash

# Run particle count variations
# Usage:
#   ./run_particle_sweep.sh
#   ./run_particle_sweep.sh L_rest.bag    # to run only that bag

MODES=("AMCL")   # Can adjust as desired
PARTICLE_COUNTS=(5 10)  # particle counts to test
SCENARIOS=("M")  # C=Conservative, M=Medium, A=Aggressive
RESULTS_DIR="$(rospack find mcmh_localization)/results"
DEFAULT_BAG_DIR="$(rospack find mcmh_localization)/bags"
PARAMS_DIR="$(rospack find mcmh_localization)/params"
# Optional: force one param file for every mode/scenario (name in params/ or a path).
# Leave empty to pick automatically from mode + scenario. Can also be set from the shell:
#   PARAM_FILE_OVERRIDE=my_params.yaml ./run_particle_sweep.sh
PARAM_FILE_OVERRIDE="${PARAM_FILE_OVERRIDE:-}"
REPEATS=50   # number of repeats per configuration
CLEAR=0   # Clean the results dir?
MODEL="turtlebot3_${TURTLEBOT3_MODEL:-waffle}"  # TurtleBot3 model (waffle or burger)
mkdir -p "$RESULTS_DIR"

# Remove only generated result files (safe filter)
# if [ "$CLEAR" -eq 1 ] ; then
#     echo "Cleaning previous results..."
#     find "$RESULTS_DIR" -depth -type f \( \
#         -name "*.txt" -o \
#         -name "*.html" -o \
#         -name "*.png" \
#     \) -delete
# fi

# Remove every file in results/
if [ "$CLEAR" -eq 1 ] ; then
    echo "Cleaning previous results..."
    rm -rf "$RESULTS_DIR/"
fi

scenario_profile() {
    case "$1" in
        C) echo "conservative" ;;
        M) echo "medium" ;;
        A) echo "aggressive" ;;
        *) echo "$1" ;;
    esac
}

mode_param_file() {
    local MODE="$1"
    local SCENARIO="$2"
    local PROFILE
    local MODE_LC
    local CANDIDATE

    if [ -n "$PARAM_FILE_OVERRIDE" ]; then
        if test -f "$PARAM_FILE_OVERRIDE"; then
            echo "$PARAM_FILE_OVERRIDE"
        elif test -f "$PARAMS_DIR/$PARAM_FILE_OVERRIDE"; then
            echo "$PARAMS_DIR/$PARAM_FILE_OVERRIDE"
        elif test -f "$PARAMS_DIR/$PARAM_FILE_OVERRIDE.yaml"; then
            echo "$PARAMS_DIR/$PARAM_FILE_OVERRIDE.yaml"
        else
            echo "Error: PARAM_FILE_OVERRIDE '$PARAM_FILE_OVERRIDE' not found (also tried $PARAMS_DIR/)." >&2
            exit 1
        fi
        return
    fi

    PROFILE="$(scenario_profile "$SCENARIO")"
    MODE_LC="$(printf '%s' "$MODE" | tr '[:upper:]' '[:lower:]')"
    CANDIDATE="$PARAMS_DIR/${MODE_LC}_${PROFILE}.yaml"

    if test -f "$CANDIDATE"; then
        echo "$CANDIDATE"
    elif test -f "$PARAMS_DIR/amhmcl_${PROFILE}.yaml"; then
        echo "$PARAMS_DIR/amhmcl_${PROFILE}.yaml"
    elif test -f "$PARAMS_DIR/$SCENARIO"; then
        echo "$PARAMS_DIR/$SCENARIO"
    else
        echo "Error: parameter file not found for mode '$MODE' and scenario '$SCENARIO'." >&2
        echo "Expected: $CANDIDATE" >&2
        exit 1
    fi
}

mkdir -p "$RESULTS_DIR/plots"
for SCENARIO in "${SCENARIOS[@]}"; do
    mkdir -p "$RESULTS_DIR/$SCENARIO/plots"
done

# roslaunch output of each run goes here instead of the terminal
LOG_DIR="$RESULTS_DIR/logs"
mkdir -p "$LOG_DIR"

RUN_TIMEOUT=100   # seconds before a run is killed
STATUS_DRAWN=0
RUN_IDX=0
HUNG_RUNS=0

# Draws a 2-line status (header + progress bar), overwriting the previous one.
#   $1 = header text, $2 = extra info shown after the bar
draw_status() {
    local cols width filled pct header bar empty
    cols=$(tput cols 2>/dev/null || echo 120)
    width=40
    filled=$(( RUN_IDX * width / TOTAL_RUNS ))
    pct=$(( RUN_IDX * 100 / TOTAL_RUNS ))
    bar=$(printf '%*s' "$filled" '' | tr ' ' '#')
    empty=$(printf '%*s' "$((width - filled))" '' | tr ' ' '-')
    header="${1:0:$((cols - 1))}"   # truncate so the line never wraps
    [ "$STATUS_DRAWN" -eq 1 ] && printf '\033[1A'   # go back up to the header line
    printf '\r\033[2K%s\n\033[2K[%s%s] %3d%% (%d/%d) | %s' \
        "$header" "$bar" "$empty" "$pct" "$RUN_IDX" "$TOTAL_RUNS" "$2"
    STATUS_DRAWN=1
}

# Finish the status block so normal prints don't overwrite it
end_status() {
    [ "$STATUS_DRAWN" -eq 1 ] && printf '\n'
    STATUS_DRAWN=0
}
trap 'end_status; exit 130' INT TERM

export ROS_MASTER_URI=http://localhost:11311
export ROS_HOSTNAME=localhost
############################################
# Start roscore if it is not already running
############################################
if ! pgrep -f roscore > /dev/null; then
    echo "Starting roscore..."
    roscore > "$LOG_DIR/roscore.log" 2>&1 &
    ROSCORE_PID=$!
fi

echo "Waiting for roscore..."
until rostopic list >/dev/null 2>&1; do
    sleep 1
done
echo "roscore is ready!"

echo "Warming up numba..."
python3 app/scripts/warmup_numba.py > "$LOG_DIR/warmup_numba.log" 2>&1

# Determine source of bags
if [ $# -eq 0 ]; then
    BAGS=("$DEFAULT_BAG_DIR"/*.bag)
else
    BAGS=()
    for ARG in "$@"; do
        if [ ! -f "$ARG" ] && [ ! -d "$ARG" ]; then
            ARG="$DEFAULT_BAG_DIR/$ARG"
        fi

        if [ -f "$ARG" ]; then
            BAGS+=("$ARG")
        elif [ -d "$ARG" ]; then
            for BAG_FILE in "$ARG"/*.bag; do
                [ -e "$BAG_FILE" ] && BAGS+=("$BAG_FILE")
            done
        else
            echo "Warning: invalid argument ($ARG), ignored."
        fi
    done
    if [ ${#BAGS[@]} -eq 0 ]; then
        echo "Error: no valid .bag file found."
        exit 1
    fi
fi

TOTAL_RUNS=$(( ${#SCENARIOS[@]} * ${#BAGS[@]} * ${#MODES[@]} * ${#PARTICLE_COUNTS[@]} * REPEATS ))
echo "Results: $RESULTS_DIR | roslaunch logs: $LOG_DIR"
echo

# Main loop: for each C/M/A scenario, bag, mode and particle count
for SCENARIO in "${SCENARIOS[@]}"; do
    SCENARIO_RESULTS_DIR="$RESULTS_DIR/$SCENARIO"

    for BAG in "${BAGS[@]}"; do
        BAG_NAME=$(basename "$BAG" .bag)
        for MODE in "${MODES[@]}"; do
            PARAM_FILE="$(mode_param_file "$MODE" "$SCENARIO")" || { end_status; exit 1; }
            for PCOUNT in "${PARTICLE_COUNTS[@]}"; do
                for ((i=1; i<=REPEATS; i++)); do
                    HEADER="=== Running scenario $SCENARIO | $MODE with $BAG_NAME ($PCOUNT particles, run $i/$REPEATS) ==="
                    export BAG_FILE="$BAG"
                    RESULT_NAME="${BAG_NAME}_${MODE}_${PCOUNT}p_run${i}"

                    roslaunch mcmh_localization test_algs.launch \
                        mode:=$MODE \
                        result_name:=$RESULT_NAME \
                        robot_name:=$MODEL \
                        param_file:="$PARAM_FILE" \
                        results_dir:="$SCENARIO_RESULTS_DIR" \
                        init_particles:="$PCOUNT" \
                        max_particles:="$((PCOUNT * 2))" \
                        min_particles:="$((PCOUNT / 10))" \
                        > "$LOG_DIR/${SCENARIO}_${RESULT_NAME}.log" 2>&1 &

                    LAUNCH_PID=$!
                    START=$SECONDS
                    # Poll instead of a blocking wait so the status line can refresh
                    while kill -0 "$LAUNCH_PID" 2>/dev/null; do
                        ELAPSED=$(( SECONDS - START ))
                        if [ "$ELAPSED" -ge "$RUN_TIMEOUT" ]; then
                            kill "$LAUNCH_PID" 2>/dev/null
                            HUNG_RUNS=$((HUNG_RUNS + 1))
                            break
                        fi
                        draw_status "$HEADER" "run time ${ELAPSED}s/${RUN_TIMEOUT}s | timeouts: $HUNG_RUNS"
                        sleep 1
                    done
                    wait "$LAUNCH_PID" 2>/dev/null

                    RUN_IDX=$((RUN_IDX + 1))
                    draw_status "$HEADER" "cooldown... | timeouts: $HUNG_RUNS"
                    sleep 5
                done
            done
        done
    done
done
end_status
echo "Sweep finished: $RUN_IDX runs, $HUNG_RUNS timed out."


############################################
# Stop roscore
############################################
if [ ! -z "$ROSCORE_PID" ]; then
    kill $ROSCORE_PID
fi

# Generate plots
echo "Generating plots..."

source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash

PLOT_SCRIPT="$(rospack find mcmh_localization)/scripts/plot_particle_sweep_results.py"
EVAL_SCRIPT="$(rospack find mcmh_localization)/scripts/offline_evaluate.py"

if [ -f "$PLOT_SCRIPT" ]; then
    python3 "$EVAL_SCRIPT"  # Generate evaluation CSVs
    python3 "$PLOT_SCRIPT"
else
    echo "Error: plot script not found!"
fi
