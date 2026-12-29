"""Opções binárias: SOMENTE estudo com dados históricos. Não há saldo, corretora nem sinal ao vivo.

Premissas: entrada na abertura do minuto seguinte ao sinal, vencimento no fechamento do último minuto,
empate conta como perda. Plataformas reais usam cotação própria e atraso, o que tende a piorar o resultado."""
import numpy as np
import pandas as pd

from . import dados, estatistica as est, estrategias as e

VENCIMENTOS = (1, 2, 5, 10, 15)
PAYOUTS = (.65, .70, .75, .80, .85, .90)
ENTRADAS = (1, 2, 3, 5)


def equilibrio(payout):
    return 1 / (1 + payout)


def direcoes(df):
    """+1 = CALL, -1 = PUT, 0 = aguardar."""
    r, m, l = e.ema(df.close, 9), e.ema(df.close, 21), e.ema(df.close, 50)
    acima = (r > m)
    ant = acima.shift(fill_value=False)
    ok = l.notna()
    inf, _, sup = e.bollinger(df.close)
    i = e.rsi(df.close)
    topo, fundo = df.high.rolling(20).max().shift(), df.low.rolling(20).min().shift()
    monta = lambda c, p: np.where(c & ok, 1, np.where(p & ok, -1, 0))
    return {"Tendência": monta(acima & ~ant & (df.close > l), ~acima & ant & (df.close < l)),
            "Reversão": monta((df.close < inf) & (i < 30), (df.close > sup) & (i > 70)),
            "Price Action": monta(df.close > topo, df.close < fundo)}


def avaliar(df, direcao, minutos):
    """Resultado (1 ganhou, 0 perdeu) de operações que não se sobrepõem."""
    ab, fe, ts = df.open.to_numpy(), df.close.to_numpy(), df.ts.to_numpy()
    out, livre = [], 0
    for i in np.flatnonzero(direcao):
        fim = i + minutos
        if i < livre or fim >= len(df) or ts[fim] - ts[i] != minutos * 60_000:
            continue
        dif = fe[fim] - ab[i + 1]
        out.append(int(dif * direcao[i] > 0))
        livre = fim
    return out


def executar(cfg, fonte, agora, avisos):
    lab, series = cfg["laboratorio"], {}
    for a in lab["ativos_binarias"]:
        try:
            df = fonte.candles(a, "1m", agora - lab["dias_1m"] * est.DIA, agora)
            for nome, d in direcoes(df).items():
                for v in VENCIMENTOS:
                    series.setdefault((nome, v), []).extend(avaliar(df, d, v))
        except dados.DadosRuins as erro:
            avisos.append("Binárias: " + str(erro))
    linhas = []
    for (nome, v), x in series.items():
        n, ac = len(x), sum(x)
        # z=2.94 corrige o fato de testarmos 15 combinações ao mesmo tempo (Bonferroni)
        lo, hi = est.wilson(ac, n, 2.94)
        taxa = ac / n if n else None
        linhas.append({"estrategia": nome, "vencimento": v, "n": n, "acerto": taxa, "ic": [lo, hi],
                       "seq_perdas": est.maior_sequencia(1 - k for k in x),
                       "por_real": {f"{p:.0%}": (taxa * (1 + p) - 1 if n else None) for p in PAYOUTS},
                       "viavel_85": bool(n and lo > equilibrio(.85))})
    return {"dias": lab["dias_1m"], "equilibrio": {f"{p:.0%}": equilibrio(p) for p in PAYOUTS}, "linhas": linhas,
            "entradas": list(ENTRADAS)}
