-- Every prediction the API makes (Day 7 Task 2). Safe to re-run.
CREATE TABLE IF NOT EXISTS predictions_log (
    id                BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id        UUID         NOT NULL,
    order_id          TEXT,
    created_at        TIMESTAMPTZ  NOT NULL DEFAULT now(),
    model_name        TEXT         NOT NULL,
    model_version     TEXT         NOT NULL,
    features          JSONB        NOT NULL,
    late_probability  DOUBLE PRECISION NOT NULL CHECK (late_probability BETWEEN 0 AND 1),
    high_risk         BOOLEAN      NOT NULL,
    threshold         DOUBLE PRECISION NOT NULL,
    latency_ms        DOUBLE PRECISION NOT NULL,
    snapshot_as_of    TIMESTAMP    NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_predictions_log_created ON predictions_log (created_at);
CREATE INDEX IF NOT EXISTS ix_predictions_log_request ON predictions_log (request_id);
