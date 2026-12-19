# Lab 5, optional enrichment for Part 4: check the topology

This check is optional enrichment. It is not required work. It shows that PENNY sees the same topology as the hardware, and it takes approximately 10 minutes. If you do it, put the table and your two answers under **Part 4** in `discussions.md`.

1. Write these commands in a file `topo.sh` in your lab folder:

   ```
   nvidia-smi topo -m
   nvidia-smi --query-gpu=index,pci.bus_id --format=csv
   mpirun -np 2 ./scripts/penny_run.sh ./build/penny_check
   ```

2. Run the file as one job, so that the three commands use the same GPUs:

   ```
   gpu-run bash topo.sh
   ```

3. Read the output.
   - `nvidia-smi topo -m` gives the link between each two devices of the box: `NV4` is NVLink with 4 links, and `PHB` is PCIe through the host bridge of the CPU.
   - The second command gives the PCI bus address of each GPU.
   - `penny_check` prints, for each rank, its box, its node number and the bus address of its GPU. For channel 0, it prints the next rank of the ring and the transport to that rank:

     ```
     [rank 0] host penny1, node 0, local rank 0 of 2, device 0, bus 0000:07:00.0
     [rank 0] default: channel 0 sends to rank 1 through p2p, 0 proxy connections
     ```

4. If the cluster has two boxes, do the same for 4 GPUs. Change the last line of `topo.sh` to `mpirun -np 4 ...`, and put `srun -l --nodes=2 --ntasks=2 --ntasks-per-node=1` before each of the two `nvidia-smi` lines. Those two commands then run on the two boxes, and each line of their output starts with `0:` (the first box) or `1:` (the second box). Run the file with `gpu-run -g 4 bash topo.sh`.

5. Make a table with one row for each connection of the ring of channel 0:

   | From (rank, box, bus) | To (rank, box, bus) | Hardware link (from `nvidia-smi`) | Transport that PENNY selected |
   |---|---|---|---|

6. Answer in one or two sentences each:
   - Does the transport of each connection agree with the hardware? Which data of `penny_check` does PENNY use to select the transport?
   - Which connection limits the speed of this ring? Which of your Task 4A numbers shows it?
