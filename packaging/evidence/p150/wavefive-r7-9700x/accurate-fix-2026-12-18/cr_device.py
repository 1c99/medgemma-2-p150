"""cleanroom_v2.py device, unchanged, with the device outputs and the results file redirected (argv[1] = evidence
dir), so the committed results.json and the device outputs it hashes are left as they are."""
import os
import sys

sys.path.insert(0, "code/scripts")
import cleanroom_v2 as c  # noqa: E402

fix = c.CACHE / os.environ.get("FIX_SUBDIR", "fix-precision")
fix.mkdir(parents=True, exist_ok=True)
c._dev_path = lambda split, profile: fix / f"{split}.device.{profile}.safetensors"
c.EVIDENCE = c.ROOT / sys.argv[1]
c.main(["device"])
