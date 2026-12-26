"""Tests of roborcv/api.py."""
from roborcv.api import build_record


def test_build_record_minimal():
    fight = {"fight": {"player1": {"name": "A", "cleanName": "a", "slotIdx": "0", "tournamentID": "t", "gameID": "g",
                                   "WeightClass": "3", "isWinner": "1", "winAnnotation": "KO", "startTime": "100",
                                   "stopTime": "190", "duration": "180"},
                       "player2": {"name": "B", "cleanName": "b", "slotIdx": "1", "tournamentID": "t", "gameID": "g",
                                   "WeightClass": "3", "isWinner": "0", "winAnnotation": "KO", "startTime": "100",
                                   "stopTime": "190", "duration": "180"}}}
    feeds = {"fightStartOffset": 5.0, "recordings": [
        {"camera": "Cage-6-Overhead-High", "s3path": "https://x/streams/Cage-6-Overhead-High-2026-12-05_18-37-47.391.mp4",
         "proxy720": "https://x/proxy/a_720p.mp4"}]}
    rec = build_record(fight, feeds)
    assert rec.names == ["A", "B"] and rec.winner_slot == 0 and rec.cage == "6" and rec.weight_class == 3
    assert rec.recordings[0].role == "fixed"
