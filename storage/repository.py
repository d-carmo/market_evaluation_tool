"""Database repository — all SQLAlchemy operations isolated here."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone, timedelta

from sqlalchemy.orm import Session, selectinload

from data.models import AccuracyRecord, StoredPrediction, TickerReport
from storage.orm_models import (
    AccuracyORM, AiBriefORM, NewsCaseORM, PaperHoldingORM, PredictionRecord, SentimentSnapshotORM, SuggestionORM,
    TickerRecord, TickerWeightsORM,
)

logger = logging.getLogger(__name__)


class PredictionRepository:
    def __init__(self, db: Session) -> None:
        self._db = db

    def store(self, report: TickerReport, signals_json: str | None = None) -> int:
        """Persist a TickerReport and return the new record id."""
        sc = report.score
        pred = report.prediction
        ext = pred.extended_forecast
        votes = {fc.horizon_days: fc.votes for fc in pred.forecasts if fc.votes}
        rec = PredictionRecord(
            ticker=report.ticker,
            market_type=report.market_type,
            generated_at=report.generated_at,
            model_used=pred.model,
            current_price=pred.current_price,
            short_horizon=pred.short_forecast.horizon_days,
            short_low=pred.short_forecast.low,
            short_mid=pred.short_forecast.mid,
            short_high=pred.short_forecast.high,
            short_direction=pred.short_forecast.direction,
            short_confidence=pred.short_forecast.confidence,
            long_horizon=pred.long_forecast.horizon_days,
            long_low=pred.long_forecast.low,
            long_mid=pred.long_forecast.mid,
            long_high=pred.long_forecast.high,
            long_direction=pred.long_forecast.direction,
            long_confidence=pred.long_forecast.confidence,
            extended_horizon=ext.horizon_days if ext else None,
            extended_low=ext.low if ext else None,
            extended_mid=ext.mid if ext else None,
            extended_high=ext.high if ext else None,
            extended_direction=ext.direction if ext else None,
            extended_confidence=ext.confidence if ext else None,
            short_chance_up=pred.short_forecast.chance_up,
            long_chance_up=pred.long_forecast.chance_up,
            extended_chance_up=ext.chance_up if ext else None,
            composite_score=sc.score,
            action=sc.action,
            score_confidence=sc.confidence,
            signals_json=signals_json,
            votes_json=json.dumps(votes) if votes else None,
            bar_at=report.bar_at,
        )
        self._db.add(rec)
        self._db.commit()
        self._db.refresh(rec)
        return rec.id

    def get_latest(self, ticker: str) -> PredictionRecord | None:
        return (
            self._db.query(PredictionRecord)
            .filter(PredictionRecord.ticker == ticker)
            .order_by(PredictionRecord.generated_at.desc())
            .first()
        )

    def get_history(self, ticker: str, limit: int = 50) -> list[PredictionRecord]:
        return (
            self._db.query(PredictionRecord)
            .filter(PredictionRecord.ticker == ticker)
            .order_by(PredictionRecord.generated_at.desc())
            .limit(limit)
            .all()
        )

    def get_all_latest(self) -> list[PredictionRecord]:
        """One row per ticker — the most recent prediction for each."""
        from sqlalchemy import func
        subq = (
            self._db.query(
                PredictionRecord.ticker,
                func.max(PredictionRecord.generated_at).label("max_gen"),
            )
            .group_by(PredictionRecord.ticker)
            .subquery()
        )
        return (
            self._db.query(PredictionRecord)
            .join(subq, (PredictionRecord.ticker == subq.c.ticker) &
                        (PredictionRecord.generated_at == subq.c.max_gen))
            .all()
        )

    def get_unevaluated_past_horizon(self) -> list[PredictionRecord]:
        """Records with a horizon that has elapsed with no accuracy evaluation."""
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        # Find predictions where long horizon has passed
        candidates = (
            self._db.query(PredictionRecord)
            .options(selectinload(PredictionRecord.accuracy_records))
            .all()
        )
        result = []
        for rec in candidates:
            gen = rec.generated_at
            elapsed_days = (now - gen).days
            existing_horizons = {a.horizon_days for a in rec.accuracy_records}
            for horizon in filter(None, (rec.short_horizon, rec.long_horizon, rec.extended_horizon)):
                if elapsed_days >= horizon and horizon not in existing_horizons:
                    result.append(rec)
                    break
        return result

    def tickers(self) -> list[str]:
        rows = self._db.query(PredictionRecord.ticker).distinct().all()
        return [r[0] for r in rows]


class AccuracyRepository:
    def __init__(self, db: Session) -> None:
        self._db = db

    def store(self, rec: AccuracyORM) -> None:
        self._db.add(rec)
        self._db.commit()

    def get_for_ticker(self, ticker: str, horizon: int | None = None, limit: int = 200) -> list[AccuracyORM]:
        q = self._db.query(AccuracyORM).filter(AccuracyORM.ticker == ticker)
        if horizon is not None:
            q = q.filter(AccuracyORM.horizon_days == horizon)
        return q.order_by(AccuracyORM.evaluated_at.desc()).limit(limit).all()

    def summary(self, ticker: str, horizon: int) -> dict:
        records = self.get_for_ticker(ticker, horizon=horizon)
        if not records:
            return {"ticker": ticker, "horizon_days": horizon, "n_evaluated": 0,
                    "direction_accuracy_pct": 0.0, "mean_price_error_pct": 0.0}
        n = len(records)
        correct = sum(1 for r in records if r.direction_correct)
        errors = [abs(r.price_error_pct) for r in records]
        return {
            "ticker": ticker,
            "horizon_days": horizon,
            "n_evaluated": n,
            "n_correct": correct,
            "direction_accuracy_pct": round(correct / n * 100, 1),
            "always_up_accuracy_pct": round(
                sum(1 for r in records if r.actual_direction == "UP") / n * 100, 1),
            "mean_price_error_pct": round(sum(errors) / n, 2),
        }

    def count_since_mtime(self, ticker: str, horizon: int, since: datetime) -> int:
        return (
            self._db.query(AccuracyORM)
            .filter(
                AccuracyORM.ticker == ticker,
                AccuracyORM.horizon_days == horizon,
                AccuracyORM.evaluated_at >= since,
            )
            .count()
        )


def _detect_market_type(symbol: str) -> str:
    """Infer market type from ticker symbol conventions."""
    if symbol.endswith("-USD"):
        return "crypto"
    if symbol.endswith("=F"):
        return "commodity"
    return "stock"


class TickerRepository:
    def __init__(self, db: Session) -> None:
        self._db = db

    def get_all_active(self) -> dict[str, str]:
        """Return {symbol: market_type} for all active tickers."""
        rows = self._db.query(TickerRecord).filter(TickerRecord.active == True).all()
        return {r.symbol: r.market_type for r in rows}

    def add(self, symbol: str, market_type: str | None = None) -> TickerRecord:
        """Add a ticker; infers market_type if not provided. Returns existing row if duplicate."""
        symbol = symbol.upper()
        existing = self._db.query(TickerRecord).filter(TickerRecord.symbol == symbol).first()
        if existing:
            if not existing.active:
                existing.active = True
                self._db.commit()
                self._db.refresh(existing)
            return existing
        rec = TickerRecord(
            symbol=symbol,
            market_type=market_type or _detect_market_type(symbol),
            active=True,
        )
        self._db.add(rec)
        self._db.commit()
        self._db.refresh(rec)
        return rec

    def remove(self, symbol: str) -> bool:
        """Deactivate a ticker (soft delete). Returns True if found."""
        rec = self._db.query(TickerRecord).filter(
            TickerRecord.symbol == symbol.upper()
        ).first()
        if rec is None:
            return False
        rec.active = False
        self._db.commit()
        return True

    def count(self) -> int:
        return self._db.query(TickerRecord).filter(TickerRecord.active == True).count()

    def seed_from_file(self, cfg_path: str = "ticker.cfg") -> int:
        """Populate tickers table from ticker.cfg. Returns number of tickers added."""
        from pathlib import Path
        path = Path(cfg_path)
        if not path.exists():
            return 0

        section_to_type = {"[stocks]": "stock", "[crypto]": "crypto", "[commodities]": "commodity"}
        current_type: str | None = None
        added = 0

        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower() in section_to_type:
                current_type = section_to_type[line.lower()]
            elif current_type:
                symbol = line.upper()
                existing = self._db.query(TickerRecord).filter(
                    TickerRecord.symbol == symbol
                ).first()
                if not existing:
                    self._db.add(TickerRecord(symbol=symbol, market_type=current_type, active=True))
                    added += 1

        if added:
            self._db.commit()
        return added


class TickerWeightsRepository:
    """CRUD for per-ticker learned signal weights."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def get(self, ticker: str) -> TickerWeightsORM | None:
        return (
            self._db.query(TickerWeightsORM)
            .filter(TickerWeightsORM.ticker == ticker)
            .first()
        )

    def upsert(self, ticker: str, weights_dict: dict[str, float]) -> TickerWeightsORM:
        """Create or update learned weights for a ticker. Returns the ORM row."""
        _WEIGHT_FIELDS = ("rsi", "macd", "trend", "volume", "bb", "stoch",
                          "sentiment", "xgb_blend", "lstm_blend", "rf_blend")
        _DEFAULTS: dict[str, float] = {
            "rsi": 1.0, "macd": 1.5, "trend": 2.0, "volume": 0.8,
            "bb": 1.0, "stoch": 0.8, "sentiment": 0.5,
            "xgb_blend": 0.50, "lstm_blend": 0.25, "rf_blend": 0.25,
        }
        row = self.get(ticker)
        if row is None:
            row = TickerWeightsORM(
                ticker=ticker,
                **{k: weights_dict.get(k, _DEFAULTS[k]) for k in _WEIGHT_FIELDS},
                update_count=1,
                updated_at=datetime.utcnow(),
            )
            self._db.add(row)
        else:
            for key in _WEIGHT_FIELDS:
                if key in weights_dict:
                    setattr(row, key, weights_dict[key])
            row.update_count += 1
            row.updated_at = datetime.utcnow()
        self._db.commit()
        self._db.refresh(row)
        return row

    def get_all(self) -> list[TickerWeightsORM]:
        return self._db.query(TickerWeightsORM).order_by(TickerWeightsORM.ticker).all()


def block_weights(rows: list[SuggestionORM]) -> list[float]:
    """Share of the money for each stock of one trade block, by `risk_weights`."""
    import pandas as pd
    from prediction.ranking import risk_weights
    moves = pd.Series([r.typical_move for r in rows], dtype=float)
    return risk_weights(moves, pd.Series(0, index=moves.index)).tolist()


class SuggestionRepository:
    """Ranked suggestions and their outcomes."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def replace_for_bar(self, bar_at: datetime, rows: list[SuggestionORM]) -> None:
        """Store a ranking, replacing an earlier one based on the same price date."""
        self._db.query(SuggestionORM).filter(SuggestionORM.bar_at == bar_at).delete()
        self._db.add_all(rows)
        self._db.commit()

    def latest(self, horizon: int) -> list[SuggestionORM]:
        """The newest ranking for a horizon, best first."""
        from sqlalchemy import func
        q = self._db.query(SuggestionORM).filter(SuggestionORM.horizon_days == horizon)
        newest = q.with_entities(func.max(SuggestionORM.bar_at)).scalar()
        return q.filter(SuggestionORM.bar_at == newest).order_by(SuggestionORM.rank).all()

    def previous_ranks(self, horizon: int) -> tuple[datetime, dict[str, tuple[int, bool]]] | None:
        """Price date of the ranking before the newest, and each stock's rank and whether it was a pick."""
        from sqlalchemy import func
        q = self._db.query(SuggestionORM).filter(SuggestionORM.horizon_days == horizon)
        newest = q.with_entities(func.max(SuggestionORM.bar_at)).scalar()
        before = q.filter(SuggestionORM.bar_at < newest).with_entities(func.max(SuggestionORM.bar_at)).scalar()
        if before is None:
            return None
        return before, {r.ticker: (r.rank, r.is_pick) for r in q.filter(SuggestionORM.bar_at == before)}

    def unscored(self) -> list[SuggestionORM]:
        return self._db.query(SuggestionORM).filter(SuggestionORM.actual_return.is_(None)).all()

    def live_record(self, horizon: int) -> dict:
        """Results of all scored picks for a horizon."""
        rows = self._db.query(SuggestionORM).filter(
            SuggestionORM.horizon_days == horizon, SuggestionORM.is_pick.is_(True),
            SuggestionORM.actual_return.isnot(None)).all()
        n = len(rows)
        if not n:
            return {"n": 0}
        return {
            "n": n,
            "picks_return": sum(r.actual_return for r in rows) / n,
            "index_return": sum(r.index_return for r in rows) / n,
            "picks_up": sum(r.actual_return > 0 for r in rows) / n,
        }

    def live_blocks(self, horizon: int, block: str) -> dict:
        """Results of a trade block, counting each finished day's block once."""
        runs: dict[datetime, list[SuggestionORM]] = {}
        for r in self._db.query(SuggestionORM).filter(SuggestionORM.horizon_days == horizon,
                                                      SuggestionORM.blocks.isnot(None)):
            if block in r.blocks.split(","):
                runs.setdefault(r.bar_at, []).append(r)
        done = [rows for rows in runs.values() if all(r.actual_return is not None for r in rows)]
        if not done:
            return {"n": 0}
        results = [sum(w * r.actual_return for w, r in zip(block_weights(rows), rows)) for rows in done]
        return {
            "n": len(done),
            "picks_return": sum(results) / len(done),
            "index_return": sum(rows[0].index_return for rows in done) / len(done),
            "picks_up": sum(r > 0 for r in results) / len(done),
        }

    def commit(self) -> None:
        self._db.commit()


class PaperRepository:
    """What each strategy's paper portfolio held, and from when."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def add(self, strategy: str, formed_at: datetime, tickers: list[str]) -> None:
        self._db.add_all(PaperHoldingORM(strategy=strategy, formed_at=formed_at, ticker=t)
                         for t in tickers)
        self._db.commit()

    def last_formed(self, strategy: str):
        """Date of the newest portfolio as a pandas Timestamp, or None."""
        return max(self.all().get(strategy, {}), default=None)

    def all(self) -> dict[str, dict]:
        """strategy -> formation date -> tickers."""
        import pandas as pd
        out: dict[str, dict] = {}
        for r in self._db.query(PaperHoldingORM).order_by(PaperHoldingORM.id):
            out.setdefault(r.strategy, {}).setdefault(pd.Timestamp(r.formed_at), []).append(r.ticker)
        return out


class NewsCaseRepository:
    """Live log of the news patterns: cases are added once and never changed, only completed."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def sync(self, cases) -> int:
        """Add new cases of a DataFrame and fill in results that are now known. Returns new cases."""
        stored = {(r.pattern, r.ticker, r.event_on, r.days): r for r in self._db.query(NewsCaseORM)}
        added = 0
        for c in cases.itertuples(index=False):
            key = (c.pattern, c.ticker, c.event_on.to_pydatetime(), int(c.days))
            row = stored.get(key)
            if row is None:
                row = NewsCaseORM(pattern=c.pattern, ticker=c.ticker, event_on=key[2], days=key[3],
                                  direction=int(c.direction), detail=c.detail[:200],
                                  seen_at=datetime.now(timezone.utc).replace(tzinfo=None))
                self._db.add(row)
                added += 1
            if row.result is None and c.result == c.result and c.usual == c.usual:     # not NaN
                row.result, row.usual = float(c.result), float(c.usual)
        self._db.commit()
        return added

    def all(self) -> list[dict]:
        """Every logged case, newest first."""
        rows = self._db.query(NewsCaseORM).order_by(NewsCaseORM.event_on.desc(), NewsCaseORM.id)
        return [{k: getattr(r, k) for k in ("pattern", "ticker", "event_on", "days", "direction", "detail",
                                            "seen_at", "result", "usual")} for r in rows]


class BriefRepository:
    """AI briefs and how their ideas did, scored with the results of the suggestions they chose from."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def latest(self) -> AiBriefORM | None:
        return self._db.query(AiBriefORM).order_by(AiBriefORM.bar_at.desc()).first()

    def save(self, brief: AiBriefORM) -> None:
        for old in self._db.query(AiBriefORM).filter(AiBriefORM.bar_at == brief.bar_at):
            self._db.delete(old)
        self._db.flush()
        self._db.add(brief)
        self._db.commit()

    def results(self) -> list[dict]:
        """One row per finished idea: horizon, stated chance, its return and the index fund's."""
        done = {(s.bar_at, s.horizon_days, s.ticker): s for s in self._db.query(SuggestionORM).filter(
            SuggestionORM.actual_return.isnot(None))}
        out = []
        for brief in self._db.query(AiBriefORM):
            for part in json.loads(brief.body)["horizons"]:
                for idea in part["ideas"]:
                    s = done.get((brief.bar_at, part["days"], idea["ticker"]))
                    if s:
                        out.append({"days": part["days"], "bar_at": brief.bar_at, "ticker": s.ticker,
                                    "chance": idea["chance_beat_index"] / 100,
                                    "result": s.actual_return, "index": s.index_return})
        return out


class SentimentRepository:
    """CRUD for persisted sentiment snapshots."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def store(self, snap) -> None:
        """Persist a SentimentSnapshot domain object."""
        from data.models import SentimentSnapshot
        rec = SentimentSnapshotORM(
            ticker=snap.ticker,
            fetched_at=snap.fetched_at.replace(tzinfo=None),
            window_hours=snap.window_hours,
            mention_count=snap.mention_count,
            sentiment_score=snap.sentiment_score,
            sentiment_velocity=snap.sentiment_velocity,
            bullish_ratio=snap.bullish_ratio,
            engagement_score=snap.engagement_score,
        )
        self._db.add(rec)
        self._db.commit()

    def get_latest(self, ticker: str) -> SentimentSnapshotORM | None:
        return (
            self._db.query(SentimentSnapshotORM)
            .filter(SentimentSnapshotORM.ticker == ticker)
            .order_by(SentimentSnapshotORM.fetched_at.desc())
            .first()
        )

    def get_previous(self, ticker: str, before_id: int) -> SentimentSnapshotORM | None:
        """Return the snapshot immediately before the given id."""
        return (
            self._db.query(SentimentSnapshotORM)
            .filter(SentimentSnapshotORM.ticker == ticker,
                    SentimentSnapshotORM.id < before_id)
            .order_by(SentimentSnapshotORM.fetched_at.desc())
            .first()
        )
