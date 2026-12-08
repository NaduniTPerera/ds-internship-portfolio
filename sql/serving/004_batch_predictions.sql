-- Daily batch scoring results + an audit row per run (Day 7 Task 6). Safe to re-run.
CREATE TABLE IF NOT EXISTS batch_predictions (
    scored_date       DATE         NOT NULL,     -- the day whose orders were scored
    order_id          TEXT         NOT NULL,
    late_probability  DOUBLE PRECISION NOT NULL CHECK (late_probability BETWEEN 0 AND 1),
    high_risk         BOOLEAN      NOT NULL,
    threshold         DOUBLE PRECISION NOT NULL,
    model_version     TEXT         NOT NULL,
    snapshot_as_of    TIMESTAMP    NOT NULL,
    run_id            UUID         NOT NULL,
    scored_at         TIMESTAMPTZ  NOT NULL DEFAULT now(),
    PRIMARY KEY (scored_date, order_id)
);

CREATE TABLE IF NOT EXISTS batch_runs (
    run_id        UUID         PRIMARY KEY,
    scored_date   DATE         NOT NULL,
    status        TEXT         NOT NULL,          -- success / failed
    orders        INTEGER,
    high_risk     INTEGER,
    attempts      INTEGER      NOT NULL,
    seconds       DOUBLE PRECISION,
    error         TEXT,
    started_at    TIMESTAMPTZ  NOT NULL,
    finished_at   TIMESTAMPTZ  NOT NULL DEFAULT now()
);
