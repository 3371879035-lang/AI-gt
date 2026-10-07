# CJ-OM strict run: precheck veto

The source, data, protocol, and K=4 freeze hashes passed on the remote RTX
4090 host. The run was then stopped before any job because the pinned remote
Python runtime is `/usr/bin/python3` 3.10.12 and has no `torch` module. The
precheck is recorded in [FAILED_PRECHECK.json](FAILED_PRECHECK.json), SHA256
`6c260646120b5ee8644929d049bfc4c1efff3be18ac521260ff450355d5ff475`.

`jobs_started=0`, `jobs_completed=0`. Installing a package, rewriting the
frozen source to another backend, or reusing the existing in-sample E235 bank
would violate the actor freeze. The RTX 4090 being visible in `nvidia-smi`
does not supply a Python training runtime by itself. No local metric, outer
curve, candidate ZIP, or official submission exists for this line.
