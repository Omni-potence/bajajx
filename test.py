import sys
print("Hello, World!", file=sys.stdout)
sys.stdout.flush()
print("This is a test.", file=sys.stderr)
sys.stderr.flush()
