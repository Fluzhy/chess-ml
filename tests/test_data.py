import io
import os

import chess
import chess.pgn
import numpy as np
import zstandard

from data import process as P
from engine import encoding as E

CFG = dict(P.DEFAULTS)

HDR = """[Event "Rated Blitz game"]
[Site "https://lichess.org/{gid}"]
[Result "{result}"]
[WhiteElo "{we}"]
[BlackElo "{be}"]
[TimeControl "{tc}"]
[Termination "{term}"]

"""
GAME1 = ("1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 Nc6 3. Bc4 Nf6 4. Ng5 d5 5. exd5 Na5 "
         "6. Bb5+ c6 7. dxc6 bxc6 8. Ba4 h6 9. Nf3 e4 10. Qe2 1-0")
# Fool's mate style short game
SHORT = "1. f3 e5 2. g4 Qh4# 0-1"
# White is up a queen and loses on time
FORFEIT = "1. e4 d5 2. exd5 Qxd5 3. Nc3 Qa5 4. d4 c6 5. Nf3 Bg4 6. h3 Bxf3 7. Qxf3 e6 8. Bd2 Qb6 9. Qg3 Qxb2 0-1"


def make_pgn(movetext, gid="abc", result="1-0", we=2100, be=2050, tc="180+0", term="Normal"):
    return HDR.format(gid=gid, result=result, we=we, be=be, tc=tc, term=term) + movetext + "\n\n"


def test_time_control():
    assert P.time_control_seconds("180+2") == 260
    assert P.time_control_seconds("60+0") == 60
    assert P.time_control_seconds("-") == float("inf")
    assert P.speed_category(60) == "bullet" and P.speed_category(260) == "blitz"
    assert P.speed_category(15) == "ultrabullet" and P.speed_category(900) == "rapid"


def test_header_filter():
    ok = dict(Result="1-0", WhiteElo="2100", BlackElo="2000", TimeControl="180+0", Termination="Normal")
    assert P.header_filter(ok, CFG) is None
    assert P.header_filter({**ok, "BlackElo": "1999"}, CFG) == "rating < min"
    assert P.header_filter({**ok, "TimeControl": "120+1"}, CFG) == "bullet"   # 160s
    assert P.header_filter({**ok, "TimeControl": "120+2"}, CFG) is None        # 200s
    assert P.header_filter({**ok, "Termination": "Abandoned"}, CFG) is not None
    assert P.header_filter({**ok, "Result": "*"}, CFG) == "no result"
    assert P.header_filter({**ok, "TimeControl": "-"}, CFG) is None            # correspondence


def test_encode_game_matches_replay():
    status, arr = P.encode_game((GAME1, 1, "Normal", CFG))
    assert status == "ok"
    game = chess.pgn.read_game(io.StringIO(make_pgn(GAME1)))
    board = game.board()
    moves = list(game.mainline_moves())
    assert len(arr["move"]) == len(moves) == 19
    planes = E.compact_to_planes(arr["mailbox"], arr["flags"], arr["ep"], arr["halfmove"])
    for i, mv in enumerate(moves):
        np.testing.assert_array_equal(planes[i], E.board_to_planes(board))
        assert arr["move"][i] == E.encode_move(mv, board.turn)
        assert E.decode_move(int(arr["move"][i]), board) == mv
        assert arr["result"][i] == (1 if board.turn == chess.WHITE else -1)
        board.push(mv)


def test_game_filters():
    assert P.encode_game((SHORT, -1, "Normal", CFG))[0] == "too short"
    # black wins on time: white flagged while a pawn down -> keep
    assert P.encode_game((FORFEIT, -1, "Time forfeit", CFG))[0] == "ok"
    # white wins on time: black flagged while only a pawn up (< 3) -> keep
    assert P.encode_game((FORFEIT, 1, "Time forfeit", CFG))[0] == "ok"
    # eval-based check takes priority when evals are present
    ev = GAME1.replace("10. Qe2", "10. Qe2 { [%eval -3.5] }")
    assert P.encode_game((ev, 1, "Time forfeit", CFG))[0] == "lost on time while winning"  # black flagged at -3.5
    ev2 = GAME1.replace("10. Qe2", "10. Qe2 { [%eval 3.5] }")
    assert P.encode_game((ev2, 1, "Time forfeit", CFG))[0] == "ok"
    assert P.encode_game(("1. e4 e5 2. Ke3?? Nf6 3. Kd3 Nc6 4. Kc3 d5 5. Kd3 Be6 6. Qxe5 1-0", 1, "Normal", CFG))[0] \
        == "illegal/unparseable move"


def test_material_forfeit_rule():
    # Scholar's mate line variant where white wins a queen, then *white* flags (result 0-1)
    txt = "1. e4 e5 2. Qh5 Nf6 3. Nc3 Nxh5 4. Nf3 Nc6 5. Bc4 Nf6 6. d3 Bc5 0-1"
    # white has lost the queen and flags: white is behind -> keep
    assert P.encode_game((txt, -1, "Time forfeit", CFG))[0] == "ok"
    txt2 = "1. e4 e5 2. Bc4 Nc6 3. Qh5 Nf6 4. Qxf7+ Ke7 5. Qxe5+ Kf7 6. Qd5+ Ke8 7. Qf7+ Kxf7 8. Bxd5 Qe7 0-1"
    # illegal (Bxd5 nothing there) -> rejected as unparseable
    assert P.encode_game((txt2, -1, "Time forfeit", CFG))[0] == "illegal/unparseable move"
    txt3 = "1. e4 e5 2. Nf3 Qh4 3. Nxh4 Bc5 4. Nf3 Nc6 5. Nc3 Nf6 6. d4 Bb6 0-1"
    # white is far ahead in material and lost on time -> reject
    assert P.encode_game((txt3, -1, "Time forfeit", CFG))[0] == "lost on time while winning"


def test_end_to_end(tmp_path):
    pgn = (make_pgn(GAME1, gid="g1") + make_pgn(SHORT, gid="g2", result="0-1")
           + make_pgn(GAME1, gid="g3", we=1500) + make_pgn(GAME1, gid="g4", tc="60+0")
           + make_pgn(GAME1, gid="g5", result="1/2-1/2", term="Normal"))
    path = tmp_path / "t.pgn.zst"
    path.write_bytes(zstandard.ZstdCompressor().compress(pgn.encode()))
    stats = P.process(str(path), str(tmp_path / "out"), 0, 2, 1000, CFG)
    assert stats["games_scanned"] == 5
    assert stats["games_kept"] == 2
    assert stats["positions_total"] == 38
    assert stats["rejected"] == {"too short": 1, "rating < min": 1, "bullet": 1}
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(tmp_path / "out") for f in fs if f.endswith(".npz")]
    total = sum(len(np.load(f)["move"]) for f in files)
    assert total == 38
