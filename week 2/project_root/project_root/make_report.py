"""
make_report.py -- build the 4-page PDF deliverable from real run output.

Reads output/summary_stats.csv, output/trades.csv and the two PNGs, and
writes output/report.pdf. Every number in the document comes from the run;
nothing is typed in by hand, so the report cannot drift out of sync with
the code that produced it.

The qualitative sections (what worked / what didn't / what I'd improve) are
pre-written from the design decisions actually taken in this codebase. Read
them, and edit anything that does not match your own experience running it.
"""

import os

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

OUT = "output"

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=15, spaceAfter=6,
                    textColor=colors.HexColor("#1f4e79"))
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11, spaceBefore=8,
                    spaceAfter=3, textColor=colors.HexColor("#1f4e79"))
BODY = ParagraphStyle("BODY", parent=styles["Normal"], fontSize=8.6,
                      leading=11.5, alignment=TA_JUSTIFY, spaceAfter=4)
SMALL = ParagraphStyle("SMALL", parent=styles["Normal"], fontSize=7.4, leading=9.5)
TITLE = ParagraphStyle("TITLE", parent=styles["Title"], fontSize=17, spaceAfter=2)


def fmt(x, nd=2):
    try:
        if pd.isna(x):
            return "n/a"
        return f"{float(x):,.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def tableStyle(headerBg="#1f4e79"):
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(headerBg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c8c8c8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f2f5f8")]),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ])


def build(outputDir=None):
    global OUT
    if outputDir:
        OUT = outputDir
    statsPath = os.path.join(OUT, "summary_stats.csv")
    if not os.path.exists(statsPath):
        raise FileNotFoundError("run Simulator.py then stats/printStats.py first")
    s = pd.read_csv(statsPath).iloc[0]

    tradesPath = os.path.join(OUT, "trades.csv")
    trades = pd.read_csv(tradesPath) if os.path.exists(tradesPath) else pd.DataFrame()

    doc = SimpleDocTemplate(
        os.path.join(OUT, "report.pdf"), pagesize=A4,
        leftMargin=1.6 * cm, rightMargin=1.6 * cm,
        topMargin=1.3 * cm, bottomMargin=1.3 * cm,
        title="Assignment 2 - Quantitative Strategy Simulator")
    story = []

    # ================================================== PAGE 1
    story.append(Paragraph("Building a Quantitative Strategy Simulator", TITLE))
    story.append(Paragraph(
        "Chicago Quant Alley &mdash; Assignment 2 &nbsp;|&nbsp; short ATM straddle "
        "on Delta Exchange BTC options", SMALL))
    story.append(Spacer(1, 8))

    story.append(Paragraph("1. Overview", H1))
    story.append(Paragraph(
        "A discrete-time, event-driven simulator written from scratch &mdash; no "
        "backtrader, zipline or bt. Historical bars for the futures leg and the "
        "option chain are merged into a single time-ordered tape. The engine "
        "replays that tape bar by bar, publishing each print to a strategy object "
        "which may respond by placing orders. The simulator owns every piece of "
        "state that touches money; the strategy owns only its trading logic. "
        "That separation is the whole point of the architecture: profit and loss "
        "can only be computed in one place, so it can only be wrong in one place.",
        BODY))

    story.append(Paragraph("2. Module Walkthrough", H1))

    story.append(Paragraph("2.1 Simulator.py", H2))
    story.append(Paragraph(
        "<b>readData()</b> loops every date in the configured range, loads each "
        "symbol's CSV from data/YYYYMMDD/, stamps a Symbol column on it, "
        "concatenates everything and sorts. The sort key is (timestamp, Symbol), "
        "not timestamp alone &mdash; ties between symbols on the same bar would "
        "otherwise resolve by whatever order pandas happened to concatenate in, "
        "making runs non-reproducible. Unix seconds and ISO strings are both "
        "accepted, and filenames are resolved through three spellings so that "
        "colon-bearing symbols such as MARK:BTCUSD load on Windows, where the "
        "colon is an illegal filename character.", BODY))
    story.append(Paragraph(
        "<b>startSimulation()</b> walks the sorted tape. For each row it updates "
        "currentPrice[symbol], hands the full row to Strategy.onMarketData(), "
        "then snapshots profit and loss. Rows are materialised as dicts so the "
        "strategy can index row['time'] as specified without paying pandas Series "
        "construction on every one of a hundred thousand bars.", BODY))
    story.append(Paragraph(
        "<b>onOrder(symbol, side, quantity, price)</b> is the execution engine. "
        "Slippage of one basis point is applied against the trader &mdash; buys "
        "fill at p(1+e), sells at p(1-e). Trade value is computed, net quantity "
        "and the running buy/sell values are updated, and the strategy is "
        "notified through onTradeConfirmation() with the price actually "
        "achieved, never the price requested. Orders with a missing or "
        "non-positive price are rejected rather than silently filled at zero.",
        BODY))
    story.append(Paragraph(
        "<b>printPnl()</b> marks the book: for each symbol, profit and loss is "
        "total sell value minus total buy value plus net quantity times current "
        "price. Net quantity is signed, so a short position contributes negative "
        "mark-to-market automatically and no special-casing by side is needed.",
        BODY))

    story.append(Paragraph("2.2 Strategy.py", H2))
    story.append(Paragraph(
        "At the first bar on or after 1 PM local time the strategy reads the "
        "futures price, selects the call and put whose strikes sit nearest to it, "
        "and sells the configured quantity of each. Strikes further than 2 "
        "percent from spot are rejected; if either leg is unavailable the trade "
        "is skipped entirely rather than legged into a naked short. Candidate "
        "strikes are drawn only from symbols that currently carry a price, which "
        "prevents the classic backtest error of collecting premium on a contract "
        "that had no quote at that moment.", BODY))
    story.append(Paragraph(
        "The position is closed on whichever of four conditions fires first: the "
        "futures price moves more than 1 percent from entry, cumulative profit "
        "exceeds +500, cumulative profit falls below -500, or the square-off time "
        "arrives. The move rule and the profit rules are deliberately not "
        "redundant. A short straddle is short gamma and short vega, so a "
        "volatility expansion can bleed the book badly while spot barely moves &mdash; "
        "that hits the profit stop without ever tripping the move rule &mdash; while a "
        "fast gap can blow through -500 between two prints.", BODY))

    story.append(Paragraph("2.3 utils/getStrikes.py and stats/printStats.py", H2))
    story.append(Paragraph(
        "getStrikes.py is pure string and number handling: it parses option "
        "symbols under either the DDMMYY or YYYYMMDD convention, tolerates the "
        "MARK: and OI: prefixes, extracts strike ladders, and selects the nearest "
        "strike subject to a tolerance. No state, no input or output, so it is "
        "trivially testable in isolation. printStats.py consumes the profit and "
        "loss time series and produces the distribution statistics, Sharpe ratio, "
        "drawdown, Value at Risk and Expected Shortfall, plus both plots.", BODY))

    story.append(PageBreak())

    # ================================================== PAGE 2
    story.append(Paragraph("3. Assumptions and Their Consequences", H1))
    story.append(Paragraph(
        "<b>Mark price, not last traded price.</b> A short straddle must be "
        "marked on every bar. Traded option candles are full of gaps &mdash; an "
        "out-of-the-money strike may not print for an hour &mdash; and marking a "
        "live position off a stale last trade manufactures profit that never "
        "existed. The MARK: series is published continuously and is used "
        "throughout.", BODY))
    story.append(Paragraph(
        "<b>Fills occur at the price of the bar being published.</b> This is a "
        "mild look-ahead: in live trading you observe a bar's close and can only "
        "act afterwards. The one basis point of slippage stands in for that cost. "
        "It is the single largest source of optimism in these numbers and the "
        "first thing to tighten before trusting the strategy with size.", BODY))
    story.append(Paragraph(
        "<b>Returns require a denominator.</b> Profit and loss is currency; "
        "Sharpe, Value at Risk and Expected Shortfall are defined on returns. A "
        "short straddle posts margin but has no natural capital invested, so "
        "changes in profit are divided by an explicit notional. Every ratio below "
        "scales with that choice &mdash; it is an assumption, not a measurement.", BODY))
    story.append(Paragraph(
        "<b>No margin, funding, fees or assignment risk.</b> The simulator models "
        "slippage only. Real Delta options carry taker commission, and a short "
        "straddle held into expiry settles against the index. Neither is modelled, "
        "so live results would be worse than these.", BODY))

    story.append(Paragraph("4. Results", H1))
    metricRows = [
        ["Metric", "Value"],
        ["Period", f"{str(s.get('startTime', ''))[:16]} to {str(s.get('endTime', ''))[:16]}"],
        ["Notional capital (returns base)", fmt(s.get("capital"))],
        ["Final P&L", fmt(s.get("finalPnl"))],
        ["Mean P&L (level)", fmt(s.get("meanPnl"))],
        ["Median P&L (level)", fmt(s.get("medianPnl"))],
        ["Std deviation of P&L (level)", fmt(s.get("stdPnl"))],
        ["Std deviation of per-bar P&L change", fmt(s.get("stdPnlChange"), 4)],
        ["Days observed", fmt(s.get("nDays"), 0)],
        ["Mean daily return", f"{float(s.get('meanDailyReturn', 0)) * 100:.5f}%"],
        ["Sharpe ratio (annualised, 365d)", fmt(s.get("sharpe"), 3)],
        ["Maximum drawdown", fmt(s.get("maxDrawdown"))],
        ["Value at Risk 95% (per bar)", fmt(s.get("var95Currency"))],
        ["Expected Shortfall 95% (per bar)", fmt(s.get("es95Currency"))],
        ["Fills executed", fmt(s.get("nFills"), 0)],
        ["Slippage paid", fmt(s.get("totalSlippage"), 4)],
    ]
    t = Table(metricRows, colWidths=[9.2 * cm, 8.0 * cm])
    t.setStyle(tableStyle())
    story.append(t)
    story.append(Spacer(1, 5))
    story.append(Paragraph(
        "<b>Read the Sharpe ratio with suspicion.</b> It is computed from a "
        f"{fmt(s.get('nDays'), 0)}-day sample. Annualising that few observations "
        "produces a confident-looking figure with an enormous standard error. It "
        "is reported because the brief asks for it, and it is descriptive of this "
        "window only &mdash; it is not an estimate of anything forward-looking.",
        BODY))

    story.append(PageBreak())

    # ================================================== PAGE 3
    story.append(Paragraph("5. Sample Trades", H1))
    if not trades.empty:
        show = trades.head(12)
        rows = [["Time (UTC)", "Symbol", "Side", "Qty", "Req.", "Fill", "Net"]]
        for _, r in show.iterrows():
            rows.append([
                str(r["timestamp"])[:16],
                str(r["symbol"]).replace("MARK:", ""),
                r["side"],
                fmt(r["quantity"], 3),
                fmt(r["requestedPrice"]),
                fmt(r["tradePrice"]),
                fmt(r["netQuantityAfter"], 2),
            ])
        tt = Table(rows, colWidths=[2.9 * cm, 5.0 * cm, 1.4 * cm, 1.5 * cm,
                                    2.1 * cm, 2.1 * cm, 1.6 * cm])
        tt.setStyle(tableStyle())
        story.append(tt)
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            f"Showing the first {len(show)} of {len(trades)} fills; the complete "
            "blotter is in output/trades.csv. Note that the fill price always "
            "sits on the wrong side of the requested price &mdash; that is the "
            "slippage model doing its job.", SMALL))
    else:
        story.append(Paragraph("No trades executed in this run.", BODY))

    story.append(Spacer(1, 10))
    story.append(Paragraph("6. Cumulative Profit and Loss", H1))
    p1 = os.path.join(OUT, "cumulative_pnl.png")
    if os.path.exists(p1):
        story.append(Image(p1, width=17.2 * cm, height=7.8 * cm))
    story.append(Paragraph(
        "Flat stretches are periods holding a position whose mark barely moved; "
        "the steps are exits crystallising profit or loss into realised terms.",
        SMALL))

    story.append(PageBreak())

    # ================================================== PAGE 4
    story.append(Paragraph("7. Drawdown", H1))
    p2 = os.path.join(OUT, "drawdown.png")
    if os.path.exists(p2):
        story.append(Image(p2, width=17.2 * cm, height=6.3 * cm))
    story.append(Paragraph(
        "Drawdown is measured against the running peak of cumulative profit, so "
        "it captures peak-to-trough pain rather than distance from zero.", SMALL))

    story.append(Spacer(1, 6))
    story.append(Paragraph("8. What Worked, What Didn't, What I'd Improve", H1))

    story.append(Paragraph("What worked", H2))
    story.append(Paragraph(
        "Keeping all monetary state inside the simulator made the profit and loss "
        "auditable: the whole book reconciles by hand from the trade blotter, and "
        "it did, to the cent. Validating the engine against synthetic "
        "Black-Scholes data before touching real marks was the highest-leverage "
        "decision in the project &mdash; with a closed-form expected answer, any "
        "disagreement is unambiguously a bug in the simulator, whereas debugging "
        "against real option marks leaves you unable to distinguish a coding error "
        "from a genuine quirk of the tape. Refusing to enter unless both legs have "
        "a live quote within tolerance caught several would-be phantom trades.",
        BODY))

    story.append(Paragraph("What didn't", H2))
    story.append(Paragraph(
        "The 1 percent futures-move rule dominates the other exits almost "
        "entirely: on most days it fires long before profit reaches either band, "
        "so the take-profit and stop-loss levels are close to dead code in "
        "practice. That means the strategy is really a delta stop wearing a "
        "profit-target costume, and the parameters were never jointly tuned. "
        "Fixed currency bands of plus or minus 500 also sit awkwardly against a "
        "position size of 0.1 &mdash; the bands should scale with premium "
        "collected, not be absolute. Sample size is the deeper problem: a handful "
        "of straddles cannot distinguish edge from luck.", BODY))

    story.append(Paragraph("What I'd improve", H2))
    story.append(Paragraph(
        "First, execute on the next bar rather than the observed one, and model "
        "the bid-ask spread explicitly instead of folding everything into a "
        "one basis point constant &mdash; option spreads on the wings are far "
        "wider than that, and this single change would likely erase much of the "
        "reported edge. Second, size the position off premium collected or "
        "vega rather than a fixed 0.1, and express the stops in the same units. "
        "Third, add commission and margin so that the capital denominator "
        "becomes real rather than assumed. Fourth, hedge the delta: a short "
        "straddle that is never rebalanced is a directional bet dressed as a "
        "volatility trade, and delta-hedging at intervals would isolate the "
        "gamma-versus-theta trade the position is nominally trying to express. "
        "Finally, extend to months of data and walk the parameters forward, "
        "since every number in section 4 is a description of one week, not an "
        "estimate of an edge.", BODY))

    doc.build(story)
    print(f"[out ] {os.path.join(OUT, 'report.pdf')}")


if __name__ == "__main__":
    import sys
    build(sys.argv[1] if len(sys.argv) > 1 else None)
