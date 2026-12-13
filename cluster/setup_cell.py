# Setup and checks on the Yale cluster (Open OnDemand Jupyter, partition education_gpu).
# One cell. Safe to run again: it updates the code and skips what is already installed or downloaded.
import codecs, os, shlex, subprocess, sys, time, urllib.error, urllib.request
from IPython.display import Image, display

WORK = os.path.expanduser("~")          # the project folder is created inside this folder
REPO_URL = "https://github.com/elai410/mechanistic-vit-registers"
REPO = os.path.join(WORK, "mechanistic-vit-registers")
LOGS = os.path.join(REPO, "runs", "logs")
PY = sys.executable                     # the Python that runs the scripts: the notebook's, or the one in ENVDIR
ENVDIR = os.path.join(WORK, "registers_env")   # your own environment, made only if the notebook's lacks packages

CORES = int(os.environ.get("SLURM_CPUS_PER_TASK") or len(os.sched_getaffinity(0)))
ENV = {k: v for k, v in os.environ.items() if k not in ("FORCE_COLOR", "CLICOLOR_FORCE")}
ENV.update(PYTHONUNBUFFERED="1", TQDM_MININTERVAL="5", NO_COLOR="1", PIP_NO_COLOR="1", GIT_TERMINAL_PROMPT="0",
           OMP_NUM_THREADS=str(CORES), MKL_NUM_THREADS=str(CORES), OPENBLAS_NUM_THREADS=str(CORES))
PLAN = ["Code", "Packages", "Package check", "Invariants on the real weights", "Baseline checks",
        "Probe checks", "Screening sheets"]
DONE = {}                               # step -> (passed, seconds)
ENV["MPLBACKEND"] = "Agg"               # draw figures to files; the notebook's own backend is not in this environment


class Stop(Exception):
    pass


def quiet(command):
    """Output of a short command, or '' if the command is missing or fails."""
    try:
        out = subprocess.run(shlex.split(command), capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def run(step, command, python=True, cwd=None, show=None):
    """Run one command in the project folder. Its output appears here as it is produced and is
    also saved in runs/logs. Stops the cell if the command fails."""
    cmd = ([PY] if python else []) + shlex.split(command)
    print(f"\n{'=' * 96}\n{step}\n$ {show or ' '.join(cmd)}\n{'=' * 96}", flush=True)
    log = None
    if os.path.isdir(os.path.join(REPO, ".git")):
        os.makedirs(LOGS, exist_ok=True)
        log = open(os.path.join(LOGS, step.lower().replace(" ", "_") + ".log"), "w")
    t0, decoder = time.time(), codecs.getincrementaldecoder("utf-8")(errors="replace")
    proc = subprocess.Popen(cmd, cwd=cwd or REPO, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        for chunk in iter(lambda: proc.stdout.read1(65536), b""):
            text = decoder.decode(chunk)
            sys.stdout.write(text)
            sys.stdout.flush()
            if log:
                log.write(text)
        code = proc.wait()
    except BaseException:
        proc.kill()
        raise
    finally:
        if log:
            log.close()
    seconds = time.time() - t0
    DONE[step] = (code == 0, seconds)
    print(f"\n[{step}: {'passed' if code == 0 else 'FAILED with exit code ' + str(code)}, {seconds:.0f} s]", flush=True)
    if code in (-9, 137):
        print("The system killed this step. That usually means the session ran out of memory: "
              "start a new session with more memory per core.")
    if code != 0:
        raise Stop(step)


def reachable(url):
    """'' if the server answers, otherwise the reason it did not."""
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=20)
        return ""
    except urllib.error.HTTPError:
        return ""                       # the server answered, which is all that is asked here
    except Exception as err:
        return f"{type(err).__name__}: {err}"


CHECK = """
import inspect, sys, torch, torchvision, timm, sklearn, scipy, numpy, matplotlib, PIL
from torchvision.datasets import OxfordIIITPet
print("python", sys.version.split()[0], "| torch", torch.__version__, "| torchvision", torchvision.__version__,
      "| timm", timm.__version__, "| numpy", numpy.__version__, "| scikit-learn", sklearn.__version__)
if "binary-category" not in inspect.getsource(OxfordIIITPet):
    sys.exit("torchvision is too old for the cat or dog labels. Upgrade torch and torchvision in this environment.")
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)
    x = torch.randn(512, 512, device="cuda")
    print("GPU", gpu.name, "|", round(gpu.total_memory / 2**30), "GiB | a test product on it is finite:",
          bool(torch.isfinite(x @ x).all()))
elif sys.argv[1] == "gpu":
    sys.exit("This session has a GPU, but PyTorch cannot use it.")
else:
    print("PyTorch runs on the CPU in this session.")
"""

sheets = [os.path.join(REPO, "runs", "screen", name) for name in ("plates.jpg", "animals.jpg")]
try:
    # ---- the session
    job = os.environ.get("SLURM_JOB_ID", "")
    print("Node", os.uname().nodename, "| partition", os.environ.get("SLURM_JOB_PARTITION", "unknown"),
          "| cores", CORES, "| job", job or "unknown")
    left = quiet(f"squeue -h -o %L -j {job}") if job else ""
    if left:
        print("Time left in this session:", left)
    maintenance = quiet("htnm")
    if maintenance:
        print("Hours to the next cluster maintenance:", maintenance)
    gpu = quiet("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    print("GPU:", gpu or "NONE. This cell still works, but the experiments need a session with "
                         "partition education_gpu and 1 GPU per node.")

    # ---- can this node reach the internet?
    print("\nInternet access from this node:")
    sites = {"github.com (the code)": "https://github.com",
             "pypi.org (the packages)": "https://pypi.org/simple/pip/",
             "huggingface.co (the model weights)": "https://huggingface.co",
             "robots.ox.ac.uk (Oxford-IIIT Pet)": "https://www.robots.ox.ac.uk/~vgg/data/pets/",
             "data.csail.mit.edu (Places365)": "http://data.csail.mit.edu/places/places365/"}
    problems = {name: reachable(url) for name, url in sites.items()}
    for name, problem in problems.items():
        print(f"  {'NOT REACHED' if problem else 'ok':<11}  {name}  {problem}")
    if all(problems.values()):
        print("\nThis node cannot reach the internet, so nothing can be downloaded from here.")
        raise Stop("Internet")

    # ---- the code
    if os.path.isdir(os.path.join(REPO, ".git")):
        run("Code", "git pull --ff-only", python=False)
    else:
        run("Code", f"git clone {REPO_URL} {shlex.quote(REPO)}", python=False, cwd=WORK)
    print("Code version:", quiet(f"git -C {shlex.quote(REPO)} log -1 --format='%h %s'"))

    # ---- the packages. The notebook's environment may be shared and read-only, so nothing is installed into it.
    own = os.path.join(ENVDIR, "bin", "python")
    if not os.path.isfile(own) and subprocess.run([PY, "-c", CHECK, "cpu"], capture_output=True).returncode == 0:
        print("\nThe notebook's environment already has every package. Nothing to install.")
        DONE["Packages"] = (True, 0)
    else:
        if not os.path.isfile(own):
            run("Own environment", f"-m venv {shlex.quote(ENVDIR)}")
        PY = own
        # The scripts must see this environment's packages only. A notebook started from a software module sets
        # PYTHONPATH to that module's packages, and Python would look there before the environment's own.
        if ENV.pop("PYTHONPATH", None):
            print("The notebook's PYTHONPATH is not passed on to the scripts.")
        ENV["PYTHONNOUSERSITE"] = "1"
        # about 3 GB the first time; pip is silent for minutes while it downloads and unpacks
        run("Packages", "-m pip install -r requirements.txt")
    run("Package check", f"-c {shlex.quote(CHECK)} {'gpu' if gpu else 'cpu'}", show="(import every package and try the GPU)")

    # ---- the three test suites: 52 of 52, 35 of 35 and 24 of 24 checks must pass
    run("Invariants on the real weights", "test_sanity.py --pretrained")
    run("Baseline checks", "test_baseline.py")
    run("Probe checks", "test_probes.py")

    # ---- the screening sheets: downloads the two datasets the first time, loads no model
    run("Screening sheets", "pilot.py --sheets-only --out runs/screen")
except Stop:
    pass

print(f"\n{'=' * 96}\nSUMMARY\n{'=' * 96}")
for step in PLAN:
    passed, seconds = DONE.get(step, (None, 0))
    print(f"  {'not run' if passed is None else 'passed ' if passed else 'FAILED '}  {step}" + (f"  ({seconds:.0f} s)" if passed is not None else ""))
if all(DONE.get(step, (False, 0))[0] for step in PLAN) and all(os.path.isfile(path) for path in sheets):
    print("\nEverything passed. The two sheets below are the files to send back:")
    for path in sheets:
        print("\n" + path)
        display(Image(filename=path))
else:
    print("\nSomething did not pass. Send back everything printed above.")
    if os.path.isdir(LOGS):
        print("The full output of each step is also in", LOGS)
