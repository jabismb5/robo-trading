"""Mercado INVENTADO, usado só para conferir o programa. Não diz nada sobre lucro."""
import numpy as np
import pandas as pd

from robo import dados


class Fonte:
    def __init__(self, agora=1_760_000_000_000, semente=1, deriva=0.0, dias=1200):
        self.agora, self.semente, self.deriva, self.dias = agora, semente, deriva, dias
        self.cache, self.fora = {}, set()

    def agora_ms(self):
        return self.agora

    def candles(self, ativo, intervalo, inicio, fim):
        if ativo in self.fora:
            raise dados.DadosRuins(f"{ativo}: fora do ar")
        passo = dados.MS[intervalo]
        if intervalo == "1d":
            h = self.candles(ativo, "1h", 0, fim)
            g = h.groupby(h.ts // passo * passo)
            d = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last(),
                              "volume": g.volume.sum(), "n": g.size()}).reset_index()
            return dados.validar(d[(d.n == 24) & (d.ts >= inicio)].drop(columns="n"), ativo)
        if (ativo, intervalo) not in self.cache:
            n = int(min(self.dias * 86_400_000 // passo, 120_000))
            t0 = 1_760_000_000_000 // passo * passo - n * passo
            n += 5000 if passo > 60_000 else 0
            rng = np.random.default_rng(self.semente + sum(map(ord, ativo + intervalo)))
            dp = 0.006 * (passo / 3_600_000) ** .5
            vol = dp * np.exp(0.5 * np.sin(np.arange(n) / 300))
            fe = 400_000 * np.exp(np.cumsum(rng.standard_t(4, n) * vol * .7 + self.deriva * dp))
            ab = np.r_[fe[0], fe[:-1]]
            mx = np.maximum(ab, fe) * (1 + abs(rng.normal(0, vol / 2)))
            mn = np.minimum(ab, fe) * (1 - abs(rng.normal(0, vol / 2)))
            self.cache[ativo, intervalo] = pd.DataFrame({"ts": t0 + np.arange(n) * passo, "open": ab, "high": mx,
                "low": mn, "close": fe, "volume": rng.lognormal(0, .6, n)})
        d = self.cache[ativo, intervalo]
        return dados.validar(d[(d.ts >= inicio) & (d.ts + passo <= fim)].copy(), ativo)
