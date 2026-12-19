# Lab 5: the class cluster

This page tells you how to get GPU time for Lab 5 and how to start each run. Where this page and the lab handout disagree about the machines, this page is correct.

## What the cluster is

- The cluster is a set of boxes. Each box has 2 NVIDIA RTX A6000 GPUs (48 GB each), 28 CPUs and 196 GB of memory.
- The two GPUs of a box connect to each other directly: through NVLink on some boxes, and only through PCIe on other boxes. The PENNY P2P transport works on the two types. The first box (`penny1`) has NVLink.
- The boxes connect to each other through Ethernet. Each box has one network card.
- All boxes show the same home folder. MPI, NCCL, CMake, the CUDA compiler and PyTorch are installed. Do not run `scripts/setup_lambda.sh`, and do not install PyTorch.
- The cluster starts with one box. We add boxes when groups need 4 GPUs. The cluster closes on December 22.

A scheduler (Slurm) owns the GPUs. You do not get a GPU when you log in: `nvidia-smi` fails in a login shell, and this is correct. You get GPUs for one command at a time, with `gpu-run`.

## Get access

1. Send the names of the members of your group and your public SSH keys to the teaching staff. A key is one line of text that starts with `ssh-ed25519` or `ssh-rsa`. Each member can send a key. Do not send a private key.
2. We send you the user name of your group, for example `group03`. All members of the group use the same user.
3. Log in with `ssh group03@68.209.105.31`.
4. Get your code, for example with `git clone`, and build it as the handout tells you. The build and the two CPU tests (`test_ring`, `test_device_sim`) need no GPU. Run them in the login shell.

   **A private repository on GitHub.** We recommend a deploy key. It gives access to one repository only, and all members of the group can use it:

   ```
   ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519     # one time, on the cluster
   cat ~/.ssh/id_ed25519.pub
   ```

   On GitHub, open your repository, then **Settings**, **Deploy keys**, **Add deploy key**. Paste the line that `cat` printed, and select **Allow write access** if you want to push from the cluster. Then use the SSH address: `git clone git@github.com:OWNER/REPOSITORY.git`.

   Other methods:
   - An HTTPS address with a fine-grained personal access token for that one repository.
   - SSH agent forwarding: log in with `ssh -A group03@68.209.105.31`. Be careful with this method. While you are logged in, the cluster can use **all** keys that are loaded in the SSH agent of your laptop, not only your GitHub key. All members of your group are the same user on the cluster, so they can use those keys too during that time.

All members of a group are the same user on the cluster, and they can be logged in at the same time. Thus:

- **One job at a time for the group.** If two members start `gpu-run` at the same time, the second job waits until the first is complete.
- **Use a separate clone for each member**, for example `~/ann/lab5` and `~/bo/lab5`. The members share one home folder, and two members who edit the same checkout overwrite the changes of each other.
- **The storage limit is for the group.** The 20 GB are for all members together.

## Run a command on GPUs: `gpu-run`

Put `gpu-run` before a command of the handout. The command then runs as a job on GPUs, and you see its output:

```
group03@penny1:~/lab5$ gpu-run mpirun -np 2 ./scripts/penny_run.sh ./build/penny_bench --sizes 1000,1048576
Job 64: 2 GPU(s), time limit 15 minutes. Output: /lambda/nfs/Lab5Cluster/home/group03/gpu-jobs/64.out
  runs on: penny1 (NVLink)
BENCH impl=penny algo=0 ranks=2 channels=2 type=float32 count=1000 check=ok ...
BENCH impl=penny algo=0 ranks=2 channels=2 type=float32 count=1048576 check=ok ...
BENCH PASS
Job 64: COMPLETED after 00:00:03.
```

A job holds its GPUs only while the command runs. Most runs of this lab take some seconds, so the wait for a GPU is usually short.

| Step of the handout | Command | What you get |
|---|---|---|
| 2 ranks on 1 GPU (logic errors) | `gpu-run -g 1 mpirun -np 2 ...` | 1 GPU. Up to 4 ranks share it. The times mean nothing. |
| 2 ranks on 2 GPUs, also with `PENNY_P2P_DISABLE=1` | `gpu-run mpirun -np 2 ...` | The 2 GPUs of one box, one for each rank. Use this for measurements. |
| 3 and 4 ranks on one box | `gpu-run -g 2 --share mpirun -np 3 ...` | The 2 GPUs of one box. Up to 4 ranks share them. The times mean nothing. |
| 4 ranks on 4 GPUs (Part 4) | `gpu-run -g 4 mpirun -np 4 ...` | 2 boxes with 2 GPUs each. |
| Training (Task 4B) | `gpu-run -g 4 ./scripts/run_train.sh 4 --comm penny --steps 200 --log penny.log` | The same. With 2 GPUs: `gpu-run ./scripts/run_train.sh 2 ...` |

- **Variables.** Put a variable before `gpu-run`: `PENNY_P2P_DISABLE=1 gpu-run mpirun -np 2 ./scripts/penny_run.sh ./build/penny_bench`. All ranks get it, also the ranks on a second box.
- **More than one command in a job.** Write the commands in a file, and run `gpu-run bash file.sh`.
- **Time limit.** A job stops after 15 minutes. Divide a long series of measurements into more than one job.
- **Stop.** Ctrl-C stops the job. The output of each job stays in `~/gpu-jobs/`.
- **Boxes.** The line `runs on:` shows the boxes of the job and the link between the GPUs of each box. Write the link type next to your numbers. Add `-n` to get a box with NVLink (1 or 2 GPUs): use it for comparisons with NCCL.
- **4 GPUs.** A 4-GPU run needs two boxes. When the cluster has one box, `gpu-run -g 4` tells you, and the staff get your request automatically.

## A shell with GPUs: `gpu-shell`

Use `gpu-shell` only when you need a debugger (`gdb`) or must look at a program while it runs, for example a rank that hangs. A session keeps its GPUs busy also when you do not type, and other groups wait.

```
group03@penny1:~/lab5$ gpu-shell
Asking for 1 GPU(s) for 30 minutes. Type "exit" when you stop: the GPUs are busy until then.
salloc: Granted job allocation 77
(gpu job 77) group03@penny1:~/lab5$ mpirun -np 2 ./scripts/penny_run.sh ./build/penny_bench < /dev/null
(gpu job 77) group03@penny1:~/lab5$ exit
salloc: Relinquishing job allocation 77
group03@penny1:~/lab5$
```

- In a session, the prompt starts with `(gpu job N)`. When it does not, you are in the login shell, and `exit` closes your login.
- Type one command at a time. If you paste many lines, the lines after `exit` are lost.

- `gpu-shell` gives 1 GPU. `gpu-shell 2` gives the 2 GPUs of one box. Up to 4 ranks can run.
- The session ends after 30 minutes. `gpu-shell 2 60` asks for 60 minutes, which is the maximum. At the end, Slurm stops all programs of the session.
- In the session, use the commands of the handout with no `gpu-run`.
- `mpirun` reads the keyboard. If you paste many lines at one time, `mpirun` can take the lines after it. Add `< /dev/null` to the `mpirun` line to prevent this.

### If a rank hangs

You can look at a rank that hangs in a `gpu-run` job, with no session. Open a second login while the job runs:

```
squeue -u $USER                  # the number of the job and its box
pgrep -u $USER -a penny_bench    # the process number of each rank on this box
gdb -p PROCESS                   # attach to one rank; "bt" shows where it waits
```

This works for a job on `penny1`, the box of your login. For a rank on a different box, start the debugger through the job: `srun --jobid=JOB --overlap -w penny2 --pty gdb -p PROCESS`. You can attach only to the processes of your group.

## The queue: `gpu-status`

`gpu-status` shows the boxes, the GPUs in use, the jobs and the queue.

- If the GPUs are in use, your job waits. You see `waiting in the queue`, and the job starts when its GPUs are free.
- The queue is not "first come, first served". A group that used less GPU time in the last day gets a higher place.
- One group can have one `gpu-run` job in operation at one time. A second job waits for the first.
- A 4-GPU job needs two boxes with no other job. Small jobs go to the same box first, to keep the other boxes free.

## What is different from the handout

The handout says that the whole lab runs on one machine. On this cluster, a 4-GPU run uses two boxes.

- **In a box, PENNY uses the P2P transport. Between the boxes, it uses the net transport.** A ring of 4 ranks thus has two P2P connections and two net connections. The net connections are much slower than the P2P connections, and they set the speed of a 4-rank run.
- **Task 4A.** Do the 4-GPU measurements as the handout tells you. To see what the net transport costs, also compare two runs on one box: `gpu-run mpirun -np 2 ...` with and without `PENNY_P2P_DISABLE=1`. With the variable set, the data between the two GPUs of the box goes through the proxy thread and MPI, but not through the network card.
- **Task 2E.** The handout says that you cannot measure this task. On two boxes, you can measure one part of it: the number of times that the ring crosses between the boxes. For example, `mpirun --map-by node` gives the ranks numbers that alternate between the boxes. You cannot measure the second part. Each box has only one network card, so all channels cross through the same card, and a different crossing GPU for each channel does not add network bandwidth here.
- **Three ranks.** `gpu-run -g 4 mpirun -np 3 ...` puts 2 ranks on the first box and 1 rank on the second box.
- **Optional enrichment.** [part4-optional-addendum.md](part4-optional-addendum.md) is a short check of the topology: you compare what `nvidia-smi` shows with what PENNY sees.

## Limits and rules

- Each group has 20 GB of storage. Above the limit, you see a STORAGE message when you log in, and you cannot start jobs until you delete files. The check runs each 5 minutes.
- One group can hold a maximum of 2 GPUs in sessions.
- Push your work to your repository frequently. The home folder is not a backup, and we delete all data on the cluster after December 22.
- We record each job (group, GPUs, start, end) and the use of each GPU. We do not record what you type.

## If something does not work

| What you see | Cause | What to do |
|---|---|---|
| `nvidia-smi` fails, or a program finds no GPU | You are in a login shell | Put `gpu-run` before the command |
| `mpirun` says "not enough slots" | More ranks than the job permits: 2 for `gpu-run`, 4 with `-g 1`, `--share` or `-g 4` | Use `--share` for 3 or 4 ranks on one box |
| "A 4-GPU run needs 2 boxes" | The cluster has one box at this time | The staff got your request. Use 2 GPUs until they add a box |
| The job waits (`Resources`, `Priority`, `QOSMaxJobsPerUserLimit`) | The GPUs are in use, other jobs are first, or your group already has a job in operation | Wait. `gpu-status` shows the queue |
| `AssocGrpSubmitJobsLimit` or "Job violates accounting/QOS policy" | Your group is above the storage limit | Delete files, then wait 5 minutes |
| "The time must be 1 to 60 minutes" | A session is limited to 60 minutes | Use `gpu-run` for runs. A session is only for a debugger |
| The terminal of VS Code has no GPU | The editor connects as a login shell | Use `gpu-run` in that terminal |

If you cannot solve a problem, write to the teaching staff. Include the command and its full output.

## The Slurm commands behind `gpu-run` and `gpu-shell`

You do not need these. They are here for those who want to know what runs. The limits are in Slurm, so they apply also when you call Slurm directly.

| Command | The Slurm command that it runs |
|---|---|
| `gpu-run CMD` | `sbatch --partition=run --nodes=1 --ntasks-per-node=2 --cpus-per-task=12 --gres=gpu:2 --time=15 script.sh` |
| `gpu-run -g 1 CMD` | `sbatch --partition=run --nodes=1 --ntasks=4 --cpus-per-task=3 --gres=gpu:1 --time=15 script.sh` |
| `gpu-run -g 4 CMD` | `sbatch --partition=run --nodes=2 --ntasks-per-node=2 --cpus-per-task=12 --gres=gpu:2 --time=15 script.sh` |
| `gpu-shell` | `salloc --partition=shell --nodes=1 --ntasks=4 --cpus-per-task=3 --gres=gpu:1 --time=30` |

Other useful commands: `squeue` (all jobs), `squeue -u $USER --start` (your jobs and their expected start), `scancel JOBID` (stop a job), `sacct -X` (your jobs of today), `sinfo` (the boxes).
