"""Cotações públicas da Binance. Este arquivo só LÊ preços: não há chave de API nem envio de ordens."""
import time

import pandas as pd
import requests

BASE = "https://data-api.binance.vision/api/v3"
MS = {"1m": 60_000, "15m": 900_000, "1h": 3_600_000, "1d": 86_400_000}
COLUNAS = ["ts", "open", "high", "low", "close", "volume"]


class DadosRuins(Exception):
    pass


def _get(rota, **params):
    erro = None
    for espera in (0, 2, 5, 15):
        time.sleep(espera)
        try:
            r = requests.get(f"{BASE}/{rota}", params=params, timeout=20)
            if r.status_code == 200:
                return r.json()
            erro = f"HTTP {r.status_code}: {r.text[:150]}"
            if r.status_code == 429:
                time.sleep(min(60, int(r.headers.get("Retry-After", 30))))
            elif 400 <= r.status_code < 500:
                break
        except requests.RequestException as e:
            erro = str(e)
    raise DadosRuins(f"Binance não respondeu ({params.get('symbol', rota)}): {erro}")


def agora_ms():
    return _get("time")["serverTime"]


def candles(ativo, intervalo, inicio, fim):
    """Candles FECHADOS entre inicio e fim (ms). O candle em formação é descartado."""
    passo, linhas, cursor = MS[intervalo], [], inicio
    while cursor < fim:
        lote = _get("klines", symbol=ativo, interval=intervalo, startTime=cursor, limit=1000)
        if not lote:
            break
        linhas += [k[:6] for k in lote if k[6] < fim]
        proximo = lote[-1][0] + passo
        if proximo <= cursor:
            break
        cursor = proximo
    df = pd.DataFrame(linhas, columns=COLUNAS).astype(float)
    df["ts"] = df["ts"].astype("int64")
    return validar(df, ativo)


def validar(df, ativo):
    if df.empty:
        raise DadosRuins(f"{ativo}: nenhum candle recebido")
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    p = df[["open", "high", "low", "close"]]
    if p.isna().any().any() or (p <= 0).any().any():
        raise DadosRuins(f"{ativo}: preço vazio ou inválido")
    if (df.high < p.max(axis=1)).any() or (df.low > p.min(axis=1)).any():
        raise DadosRuins(f"{ativo}: máxima/mínima incoerente")
    return df


def buracos(df, intervalo):
    return int((df.ts.diff().dropna() != MS[intervalo]).sum())


def atrasado(df, intervalo, agora):
    """True se o último candle fechado já deveria ter sido seguido por outro."""
    return agora - (df.ts.iloc[-1] + MS[intervalo]) > MS[intervalo] * 2
