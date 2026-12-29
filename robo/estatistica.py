import math

import numpy as np

DIA = 86_400_000


def wilson(acertos, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p, d = acertos / n, 1 + z * z / n
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (p + z * z / (2 * n) - m) / d, (p + z * z / (2 * n) + m) / d


def ic_media(x, n=3000, semente=7):
    """Intervalo de 95% da média, por reamostragem."""
    x = np.asarray(x, float)
    if len(x) < 5:
        return None
    m = np.random.default_rng(semente).choice(x, (n, len(x))).mean(axis=1)
    return [float(v) for v in np.percentile(m, [2.5, 97.5])]


def queda_maxima(v):
    v = np.asarray(v, float)
    return float((1 - v / np.maximum.accumulate(v)).max()) if len(v) else 0.0


def maior_sequencia(perdeu):
    m = c = 0
    for x in perdeu:
        c = c + 1 if x else 0
        m = max(m, c)
    return m


def resumo(trades, curva=None):
    if not trades:
        return {"n": 0}
    res = np.array([float(t["resultado"]) for t in trades])
    r = np.array([float(t["r"]) for t in trades])
    g, p = res[res > 0].sum(), -res[res <= 0].sum()
    ganhos, perdas = res[res > 0], res[res <= 0]
    s = {"n": len(res), "lucro": float(res.sum()), "acerto": float((res > 0).mean()),
         "pf": float(g / p) if p > 0 else None, "expectativa": float(r.mean()), "ic": ic_media(r),
         "payoff": float(ganhos.mean() / -perdas.mean()) if len(ganhos) and len(perdas) and perdas.mean() < 0 else None,
         "seq_perdas": maior_sequencia(res <= 0), "seq_ganhos": maior_sequencia(res > 0),
         "custos": float(sum(float(t["custos"]) for t in trades))}
    if curva is not None and len(curva):
        v = [x[1] for x in curva]
        s["retorno"], s["queda"] = float(v[-1] / v[0] - 1), queda_maxima(v)
    return s


def projecao(retornos, por_dia, capital, escala, dias, n=4000, semente=11):
    """Monte Carlo: sorteia operações já observadas. Mostra faixa de resultados, não previsão."""
    x = np.asarray(retornos, float) * escala
    if len(x) < 30:
        return None
    rng = np.random.default_rng(semente)
    qts = rng.poisson(por_dia * dias, n)
    logs = np.log1p(np.clip(x, -0.99, None))
    fim = np.array([capital * math.exp(rng.choice(logs, q).sum()) if q else capital for q in qts])
    lo, md, hi = np.percentile(fim, [5, 50, 95])
    return {"ruim": float(lo), "meio": float(md), "bom": float(hi), "chance_perder": float((fim < capital).mean())}
