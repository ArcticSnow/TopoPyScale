"""Run a command, print its wall time and the peak memory of its processes."""
import resource, subprocess, sys, time
t = time.time()
rc = subprocess.call(sys.argv[1:])
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
print(f'exit {rc}, {time.time() - t:.0f} s wall, {ru.ru_utime + ru.ru_stime:.0f} s CPU, peak RSS {ru.ru_maxrss / 1024:.0f} MB', file=sys.stderr)
