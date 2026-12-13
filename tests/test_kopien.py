"""Kopier-Test: `qsg_rng`, `qsg_model` und `qsg_anneal` sind Kopien von `isq_rng` und `isq_model` (Stück 1 der Linie) und `qae_anneal` (Stück 3) bis auf das Präfix.
Die CI sieht nur diesen Ordner, darum stehen die Prüfsummen und eingefrorenen Werte hier und nicht als Verweis auf die anderen Demos."""

import hashlib
from pathlib import Path

import numpy as np

import qsg_anneal as AN
import qsg_model as M
import qsg_rng as R

ROOT = Path(__file__).resolve().parent.parent
VORLAGE_RNG_SHA256 = "f6bbe8abab30e676299c5142535069882a29c5d0364854a7283404c511ad4def"  # isq_rng.py, Zeilenenden als LF
VORLAGE_MODEL_SHA256 = "808a5e72306276344e69efc9f6aa1e93489411a5b29a7825613c746af50a4a48"  # isq_model.py mit Präfix isq_
VORLAGE_ANNEAL_SHA256 = "9ef5eabd883e4e15b3a3477a6ef3ae09dbe3526cc02338d340284d38cfdde1ce"  # qae_anneal.py mit Präfix qae_
MIX_701 = 10817938129738334530  # mix_seed(701, 12, 20, 1, 0)
MIX_100001 = 5121737313992197645  # mix_seed(100001, 14, 50, 1, 1, 0)


def _text(name: str) -> str:
    return (ROOT / name).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_rng_ist_die_vorlage_unveraendert():
    assert _sha(_text("qsg_rng.py")) == VORLAGE_RNG_SHA256


def test_model_ist_die_vorlage_bis_aufs_praefix():
    assert _sha(_text("qsg_model.py").replace("qsg_", "isq_")) == VORLAGE_MODEL_SHA256


def test_anneal_ist_die_vorlage_bis_aufs_praefix():
    assert _sha(_text("qsg_anneal.py").replace("qsg_", "qae_")) == VORLAGE_ANNEAL_SHA256


def test_rng_referenzfolge_und_mix_seed_eingefroren():
    r = R.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]
    assert R.mix_seed(701, 12, 20, 1, 0) == MIX_701
    assert R.mix_seed(100001, 14, 50, 1, 1, 0) == MIX_100001
    assert len(M.gnp_kanten(M.instanz_rng(100001, 14, 50, 1, 1, 0), 14, 0.5, 1)) == 52


def test_model_umrechnung_prisma_gegen_aufzaehlung():
    prisma = [(0, 1, 1), (1, 2, 1), (0, 2, 1), (3, 4, 1), (4, 5, 1), (3, 5, 1), (0, 3, 1), (1, 4, 1), (2, 5, 1)]
    Q = M.maxcut_qubo(6, prisma)
    E = M.energien_qubo(Q)
    assert E.min() == -7 and int(np.sum(E == -7)) == 6
    chk = M.pruefe_aequivalenz(Q, 0.0, M.maxcut_ising_direkt(6, prisma))
    assert chk["abweichend_umgerechnet"] == 0 and chk["abweichend_direkt"] == 0


def test_anneal_findet_den_grundzustand_einer_kleinen_instanz_und_ist_reproduzierbar():
    """Zwei Spins mit J = -1 (F = -s1 s2): Grundzustände (+,+) und (-,-) mit F = -1; alle Läufe mit demselben Zufalls-Seed liefern dieselbe Folge."""

    class Inst:
        n = 2
        A = np.array([[0.0, -1.0], [-1.0, 0.0]])
        g = np.zeros(2)
        const = 0.0

    best1, _ = AN.run_sa([Inst()], 50, (1.0, 0.1), 6, 7)
    best2, _ = AN.run_sa([Inst()], 50, (1.0, 0.1), 6, 7)
    assert np.array_equal(best1, best2)
    assert np.all(best1 == -1.0)
    bt, _ = AN.run_tabu([Inst()], 20, 0.2, 6, 7)
    assert np.all(bt == -1.0)
