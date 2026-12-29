"""Prova dura da Reversao em binarias: outros periodos, atraso na entrada, cada ativo separado."""
import json
import numpy as np
from . import binarias, dados, estatistica as est
from .config import RAIZ


def main():
    agora, linhas = dados.agora_ms(), []
    for a in ("BTCUSDT", "ETHUSDT"):
        for ini in (60, 180, 360, 720):
            t = agora - ini * est.DIA
            df = dados.candles(a, "1m", t, t + 60 * est.DIA)
            ab, fe, ts = df.open.to_numpy(), df.close.to_numpy(), df.ts.to_numpy()
            d = binarias.direcoes(df)["Reversão"]
            for atraso in (0, 1):
                for v in (2, 5, 10):
                    ac, livre, bps = [], 0, []
                    for i in np.flatnonzero(d):
                        e, f = i + 1 + atraso, i + atraso + v
                        if i < livre or f >= len(df) or ts[f] - ts[i] != (f - i) * 60_000:
                            continue
                        g = (fe[f] / ab[e] - 1) * d[i]
                        ac.append(g > 0)
                        bps.append(g * 1e4)
                        livre = f
                    n, k = len(ac), int(sum(ac))
                    linhas.append({"ativo": a, "ha_dias": ini, "atraso_min": atraso, "vence": v, "n": n, "acerto": k / n,
                                   "ic": est.wilson(k, n, 2.94), "ganho_bps": float(np.mean(bps))})
    (RAIZ / "dados" / "pesquisa_bin.json").write_text(json.dumps(linhas))


if __name__ == "__main__":
    main()
