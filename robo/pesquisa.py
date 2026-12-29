"""Pesquisa v2. Regras escritas ANTES de ver o resultado:
- compra so BTC/ETH, decide no fechamento do dia, executa na abertura seguinte;
- ajuste ate 2021, validacao 2022-24, prova final desde 01/07/2024;
- nada e escolhido olhando a prova final."""
import json
import numpy as np
import pandas as pd
from . import dados
from .config import RAIZ

D = 86_400_000
ms = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)
PARTES = {"ajuste": ("2017-08-01", "2022-01-01"), "validacao": ("2022-01-01", "2024-07-01"),
          "prova": ("2024-07-01", "2100-01-01"), "tudo": ("2017-08-01", "2100-01-01")}


def diario(par, agora):
    try:
        h = dados.candles(par, "1h", ms("2017-08-01"), agora)
    except dados.DadosRuins as e:
        print(e)
        return None
    g = h.groupby(h.ts // D)
    d = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last(), "n": g.size()})
    return d[d.n >= 20]


def alvos(d):
    c, r = d.close, d.close.pct_change()
    vol = r.rolling(30).std() * 365 ** .5
    freio = (.40 / vol).clip(upper=1)
    media = lambda n: (c > c.rolling(n).mean()).astype(float).where(c.rolling(n).mean().notna())
    mom = lambda n: (c > c.shift(n)).astype(float).where(c.shift(n).notna())
    ens = sum(media(n) for n in (20, 50, 100, 200)) / 4
    a = {"segurar": c * 0 + 1, "segurar_freio": freio, "media200": media(200), "momento28": mom(28),
         "conjunto": ens, "conjunto_freio": ens * freio}
    for n in (10, 20, 50, 100, 150, 250, 300):
        a[f"media{n}"] = media(n)
    return a


def simular(d, alvo, custo, faixa=.15):
    """Peso muda na abertura seguinte e so se a diferenca passar da faixa (ordem minima de R$10)."""
    al, ab = alvo.shift().fillna(0).to_numpy(), d.open.to_numpy()
    ret = np.r_[ab[1:] / ab[:-1] - 1, d.close.iloc[-1] / ab[-1] - 1]
    w, out, pesos, giro = 0., [], [], 0.
    for x, r in zip(al, ret):
        t = 0.
        if abs(x - w) > faixa or (x == 0 and w > 0):
            t, w = abs(x - w), x
        giro += t
        pesos.append(w)
        g = (1 - t * custo) * (1 + w * r)
        out.append(g - 1)
        w = w * (1 + r) / (1 + w * r)
    s = pd.Series(out, d.index)
    s.attrs.update(giro=giro, peso=float(np.mean(pesos)))
    return s


def medir(r):
    if len(r) < 60:
        return None
    v = (1 + r).cumprod()
    pico = np.maximum(v.cummax(), 1)
    return {"dias": len(r), "ret": float(v.iloc[-1] - 1), "ano": float(v.iloc[-1] ** (365 / len(r)) - 1),
            "queda": float((1 - v / pico).max()), "sharpe": float(r.mean() / r.std() * 365 ** .5) if r.std() else 0.}


def sorte(d, alvo, custo, real, n=500):
    """Mesmo padrao de entradas deslocado no tempo ao acaso: acertar o momento importa?"""
    a, rng, m = alvo.fillna(0).to_numpy(), np.random.default_rng(3), 0
    for k in rng.integers(60, len(a) - 60, n):
        m += medir(simular(d, pd.Series(np.roll(a, k), d.index), custo))["sharpe"] >= real
    return (m + 1) / (n + 1)


def main():
    agora, out = dados.agora_ms(), {"precos": {}}
    for moeda in ("USDT", "BRL"):
        ds = {p: x for p in ("BTC" + moeda, "ETH" + moeda) if (x := diario(p, agora)) is not None}
        res = out["precos"][moeda] = {"desde": {p: str(pd.Timestamp(int(x.index[0]) * D, unit="ms").date()) for p, x in ds.items()}}
        for custo in (.001, .0025, .005):
            tab = res[str(custo)] = {}
            for nome in alvos(next(iter(ds.values()))):
                s = {p: simular(x, alvos(x)[nome], custo) for p, x in ds.items()}
                j = pd.concat(s, axis=1).dropna().mean(axis=1)
                t = {k: medir(j[(j.index >= ms(a) // D) & (j.index < ms(b) // D)]) for k, (a, b) in PARTES.items()}
                t["anos"] = {str(y): round(float((1 + g).prod() - 1), 4) for y, g in j.groupby(pd.to_datetime(j.index * D, unit="ms").year)}
                t["giro_ano"] = float(np.mean([x.attrs["giro"] / len(x) * 365 for x in s.values()]))
                t["exposicao"] = float(np.mean([x.attrs["peso"] for x in s.values()]))
                if custo == .0025 and nome in ("media200", "momento28", "conjunto", "conjunto_freio"):
                    t["sorte"] = {p: sorte(x, alvos(x)[nome], custo, medir(s[p])["sharpe"]) for p, x in ds.items()}
                tab[nome] = t
    (RAIZ / "dados" / "pesquisa.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
