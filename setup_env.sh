# Source this file in bash or zsh; do not execute it as a child shell.
export RLCAR_ROOT=/home/orin24/RLcar
unset COLCON_CURRENT_PREFIX
if [ -n "${ZSH_VERSION:-}" ]; then
    source /opt/ros/jazzy/setup.zsh
    if [ -f "$RLCAR_ROOT/install/local_setup.zsh" ]; then
        source "$RLCAR_ROOT/install/local_setup.zsh"
    fi
else
    source /opt/ros/jazzy/setup.bash
    if [ -f "$RLCAR_ROOT/install/local_setup.bash" ]; then
        source "$RLCAR_ROOT/install/local_setup.bash"
    fi
fi
export PYTHONPATH="$RLCAR_ROOT/.python_deps:${PYTHONPATH:-}"
