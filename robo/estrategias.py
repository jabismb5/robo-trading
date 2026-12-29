"""Indicadores e regras dos robôs. Toda conta usa somente o candle atual e os anteriores
(há um teste automático que garante isso). Somente compra, sem alavancagem."""
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd


def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(s, n=14):
    d = s.diff()
    alta = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    baixa = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return (100 * alta / (alta + baixa)).fillna(50)


def atr(df, n=14):
    ant = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - ant).abs(), (df.low - ant).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def macd_hist(s):
    linha = ema(s, 12) - ema(s, 26)
    return linha - ema(linha, 9)


def bollinger(s, n=20, k=2.0):
    m, dp = s.rolling(n).mean(), s.rolling(n).std(ddof=0)
    return m - k * dp, m, m + k * dp


def regime(df):
    """Condição do mercado: tendência + volatilidade em relação ao normal."""
    a = atr(df)
    e21, e50 = ema(df.close, 21), ema(df.close, 50)
    forca = (e21 - e50) / a
    vol = (a / df.close) / (a / df.close).rolling(200, min_periods=100).median()
    nome = np.select([vol > 1.8, forca > 0.75, forca < -0.75],
                     ["alta volatilidade", "tendência de alta", "tendência de baixa"], "lateral")
    return pd.Series(nome, index=df.index), vol


def _base(df, p):
    r, vol = regime(df)
    a = atr(df)
    return pd.DataFrame({"ts": df.ts, "regime": r, "vol": vol, "atr": a, "stop": p["stop_atr"] * a,
                         "alvo": p["stop_atr"] * p["alvo_r"] * a, "rsi": rsi(df.close)})


def tendencia(df, p):
    s = _base(df, p)
    r, m, l = (ema(df.close, int(p[k])) for k in ("rapida", "media", "lenta"))
    acima = r > m
    cruzou = acima & ~acima.shift(fill_value=False)
    s["entra"] = cruzou & (df.close > l) & (macd_hist(df.close) > 0)
    s["sai"] = r < m
    s["motivo"] = "média rápida cruzou para cima, preço acima da média lenta e MACD positivo"
    s["motivo_sai"] = "média rápida cruzou para baixo"
    return s


def reversao(df, p):
    s = _base(df, p)
    inf, meio, _ = bollinger(df.close, 20, p["desvios"])
    voltou = (df.close > inf) & (df.close.shift() <= inf.shift())
    s["entra"] = voltou & (s.rsi < p["rsi_max"]) & (s.regime != "tendência de baixa")
    s["sai"] = df.close >= meio
    s["motivo"] = "preço voltou para dentro da banda inferior com RSI baixo"
    s["motivo_sai"] = "preço voltou à média"
    return s


def price_action(df, p):
    s = _base(df, p)
    n = int(p["canal"])
    topo = df.high.rolling(n).max().shift()
    fundo = df.low.rolling(max(2, n // 2)).min().shift()
    faixa = (df.high - df.low).replace(0, np.nan)
    forte = ((df.close - df.open) / faixa > 0.5) & ((df.close - df.low) / faixa > 0.7)
    s["entra"] = (df.close > topo) & forte & (df.volume > p["volume_min"] * df.volume.rolling(n).mean().shift())
    s["sai"] = df.close < fundo
    s["motivo"] = f"rompeu a máxima de {n} candles com candle forte e volume"
    s["motivo_sai"] = "perdeu a mínima recente"
    return s


REGRAS = {"A": tendencia, "B": reversao, "C": price_action}

# Variações testadas no laboratório. Nenhuma entra em operação sozinha.
GRADE = {
    "A": [{}, {"stop_atr": 2.0, "alvo_r": 3.0}, {"stop_atr": 3.5}, {"rapida": 21, "media": 50, "lenta": 200}],
    "B": [{}, {"rsi_max": 30}, {"rsi_max": 40, "stop_atr": 3.0}, {"desvios": 2.5}],
    "C": [{}, {"canal": 40}, {"canal": 55, "stop_atr": 3.0}, {"volume_min": 2.0}],
}


def versao(robo, parametros):
    codigo = pathlib.Path(__file__).read_text(encoding="utf-8")
    return hashlib.sha256((codigo + robo + json.dumps(parametros, sort_keys=True)).encode()).hexdigest()[:8]
