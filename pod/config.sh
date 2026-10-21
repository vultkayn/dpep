# The configs' reader of pod/*.sh, which source this file after setting CONFIGS, the configs directory.
#     config <name> <key>      prints <CONFIGS>/<name>.yaml's value of key, a list as its items joined by spaces
# An environment variable named as a pod.yaml key in upper case supersedes that key's value (HF_HOME for hf_home,
# RESULTS_DIR for results_dir) unless empty, so that the pod's template can move them.
config() {
    python3 -c 'import os, sys, yaml
path, key = sys.argv[1:]
value = yaml.safe_load(open(path))[key]
if os.path.basename(path) == "pod.yaml":
    value = os.environ.get(key.upper()) or value   # an empty variable counts as unset
print(" ".join(map(str, value)) if isinstance(value, list) else value)' "$CONFIGS/$1.yaml" "$2"
}
