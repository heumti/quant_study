# quant_utils.py
import pandas as pd

def evaluate(equity):
    """누적 잔고 곡선을 받아 성과 지표를 딕셔너리로 반환"""
    years = (equity.index[-1] - equity.index[0]).days / 365
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1
    mdd = (equity / equity.cummax() - 1).min()

    daily = equity.pct_change().dropna()
    vol = daily.std() * (252 ** 0.5)
    sharpe = daily.mean() * 252 / vol if vol != 0 else float('nan')
    calmar = cagr / abs(mdd) if mdd != 0 else float('nan')   # 오늘 발견한 inf 문제 처리

    return {'CAGR': cagr, 'MDD': mdd, '변동성': vol, '샤프': sharpe, '칼마': calmar}


def backtest(close, signal, fee=0.002):
    """
    close  : 종가 시리즈
    signal : 1(보유) / 0(현금) 시리즈 — 그날 종가까지의 정보로 만든 신호
    fee    : 1회 거래 비용 (0.002 = 0.2%)
    """
    daily = close.pct_change().fillna(0)          # 일간 수익률

    position = signal.shift(1).fillna(0)                          # ① 미래 참조를 막으려면? (빈 칸은 0으로)

    trades = position.diff().abs().fillna(0)       # 포지션이 바뀐 날 = 1

    ret = position * daily - trades * fee                                      # ② 보유 수익 − 거래 비용

    equity = (1 + ret).cumprod()                   # 누적 잔고 곡선
    result = evaluate(equity)
    result['거래횟수'] = int(trades.sum())
    return equity, result


def show(name, result):
    """결과를 보기 좋게 출력"""
    pct = ['CAGR', 'MDD', '변동성']
    text = ' | '.join(f'{k} {v:.2%}' if k in pct else f'{k} {v:.2f}' if k != '거래횟수' else f'{k} {v}'
                      for k, v in result.items())
    print(f'{name:12} {text}')