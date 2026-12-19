
from app.pipeline.checkpoint import Checkpoint


def test_checkpoint_roundtrip(tmp_path):
    checkpoint = Checkpoint(job_id="job1")
    checkpoint.mark_stage("music")
    checkpoint.shots["0"] = "jobs/job1/work/shots/shot_0000.mp4"
    checkpoint.data["music.wav"] = "jobs/job1/work/music.wav"
    path = tmp_path / "checkpoint.json"
    checkpoint.save(path)

    restored = Checkpoint.load(path)
    assert restored is not None
    assert restored.job_id == "job1"
    assert restored.is_stage_done("music")
    assert not restored.is_stage_done("render")
    assert restored.shots["0"].endswith("shot_0000.mp4")


def test_corrupt_checkpoint_is_ignored(tmp_path):
    path = tmp_path / "checkpoint.json"
    path.write_text("{not json", encoding="utf-8")
    assert Checkpoint.load(path) is None


def test_missing_checkpoint(tmp_path):
    assert Checkpoint.load(tmp_path / "nope.json") is None
