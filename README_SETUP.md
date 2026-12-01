# Repository starter

This setup adds shared configuration, channel and quantization utilities,
receiver aggregation, a lookup-controller interface, metrics, experiment and
Raspberry Pi profiling templates, documentation, and lightweight tests.

It does not train networks, implement LDPC, run experiments, or contain results.
Keep the existing `Project Plan.md` as the full plan. The controller must be
populated using validation measurements before use.

Create an environment with:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

The existing README and project plan were left intact.
