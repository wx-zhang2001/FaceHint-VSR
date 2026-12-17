from pathlib import Path
import json

from facehint.data.dataset import FaceHintClips
from facehint.data.manifest import read_manifest, snapshot_manifest


def _row(clip, identity="id-a"):
    return dict(clip=clip, video=f"{clip}.mp4", start=0, identity=identity,
                refs=[f"ref-{identity}"], split="train")


def test_snapshot_skips_partial_line_deduplicates_and_is_stable(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "manifest_train.part0.jsonl").write_text(
        json.dumps(_row("b")) + "\n" + json.dumps(_row("a")) + "\n")
    (cache / "manifest_train.part1.jsonl").write_text(
        json.dumps(_row("b")) + "\n" + '{"clip": "incomplete"')
    first, count = snapshot_manifest(cache, "train")
    second, same_count = snapshot_manifest(cache, "train")
    assert count == same_count == 2
    assert first == second
    assert [x["clip"] for x in read_manifest(cache, "train", first)] == ["a", "b"]
    dataset = FaceHintClips(tmp_path, cache, "train", crop_sizes=(128,), manifest_path=first)
    assert len(dataset) == 2


def test_trainer_refresh_switches_only_when_snapshot_changes(tmp_path):
    from types import SimpleNamespace
    from train import Trainer

    cache = tmp_path / "cache"
    cache.mkdir()
    part = cache / "manifest_train.part0.jsonl"
    part.write_text(json.dumps(_row("old")) + "\n")
    trainer = Trainer.__new__(Trainer)
    trainer.rank, trainer.world = 0, 1
    trainer.args = SimpleNamespace(cache=str(cache), data_root=str(tmp_path))
    trainer.train_dataset_kwargs = dict(crop_sizes=(128,))
    trainer.train_manifest, _ = snapshot_manifest(cache, "train")
    trainer.train_set = FaceHintClips(tmp_path, cache, "train", crop_sizes=(128,),
                                      manifest_path=trainer.train_manifest)
    assert trainer._refresh_live_data() is None
    with part.open("a") as f:
        f.write(json.dumps(_row("new")) + "\n")
    assert trainer._refresh_live_data() == 2
    assert len(trainer.train_set) == 2
    assert [x["clip"] for x in trainer.train_set.items] == ["new", "old"]


def test_snapshot_prefers_completed_final_manifest(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "manifest_train.part0.jsonl").write_text(json.dumps(_row("old")) + "\n")
    (cache / "manifest_train.jsonl").write_text(json.dumps(_row("new")) + "\n")
    path, count = snapshot_manifest(cache, "train")
    assert count == 1
    assert [x["clip"] for x in read_manifest(cache, "train", path)] == ["new"]
