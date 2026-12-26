"""Every test run works on its own copy of the demo data. Set TEST_DATABASE_URL to run the same tests on Postgres."""
import os
import shutil
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp())
shutil.copy(Path(__file__).parent.parent / "deploy" / "seed.db", _tmp / "test.db")
os.environ.update(SIGNALSTACK_DB=str(_tmp / "test.db"), SIGNALSTACK_UPLOADS=str(_tmp / "up"), SIGNALSTACK_OUTBOX=str(_tmp / "out"),
                  LLM_PROVIDER="none", ENABLE_SCHEDULER="0", DATABASE_URL=os.environ.get("TEST_DATABASE_URL", ""), POSTGRES_URL="",
                  SECRET_KEY="only-for-tests")

from signalstack import db  # noqa: E402 - only after the settings above

db.init_db()
