CREATE TABLE IF NOT EXISTS tryon_requests (
  request_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  usage_day TEXT NOT NULL,
  usage_month TEXT NOT NULL,
  cache_visibility TEXT NOT NULL CHECK (cache_visibility IN ('catalog', 'private')),
  cache_key TEXT NOT NULL,
  daily_cap INTEGER NOT NULL CHECK (daily_cap > 0),
  monthly_cap_cents INTEGER NOT NULL CHECK (monthly_cap_cents > 0),
  reserved_cents INTEGER NOT NULL CHECK (reserved_cents >= 0),
  actual_cents INTEGER NOT NULL DEFAULT 0 CHECK (actual_cents >= 0),
  status TEXT NOT NULL CHECK (status IN ('reserved', 'succeeded', 'rejected', 'uncertain')),
  created_at INTEGER NOT NULL,
  completed_at INTEGER
) STRICT;

CREATE INDEX IF NOT EXISTS tryon_requests_user_day
  ON tryon_requests(user_id, usage_day, status);

CREATE TABLE IF NOT EXISTS modal_monthly_budget (
  usage_month TEXT PRIMARY KEY,
  reserved_cents INTEGER NOT NULL DEFAULT 0 CHECK (reserved_cents >= 0),
  spent_cents INTEGER NOT NULL DEFAULT 0 CHECK (spent_cents >= 0),
  cap_cents INTEGER NOT NULL CHECK (cap_cents > 0),
  updated_at INTEGER NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS proxy_nonces (
  nonce TEXT PRIMARY KEY,
  expires_at INTEGER NOT NULL
) STRICT;

CREATE TRIGGER IF NOT EXISTS tryon_requests_reserve
BEFORE INSERT ON tryon_requests
BEGIN
  SELECT RAISE(ABORT, 'daily_quota_exceeded')
  WHERE (
    SELECT COUNT(*)
    FROM tryon_requests
    WHERE user_id = NEW.user_id
      AND usage_day = NEW.usage_day
      AND status IN ('reserved', 'succeeded', 'uncertain')
  ) >= NEW.daily_cap;

  SELECT RAISE(ABORT, 'monthly_modal_budget_exhausted')
  WHERE COALESCE(
    (SELECT reserved_cents + spent_cents
     FROM modal_monthly_budget
     WHERE usage_month = NEW.usage_month),
    0
  ) + NEW.reserved_cents > COALESCE(
    (SELECT MIN(cap_cents, NEW.monthly_cap_cents)
     FROM modal_monthly_budget
     WHERE usage_month = NEW.usage_month),
    NEW.monthly_cap_cents
  );
END;

CREATE TRIGGER IF NOT EXISTS tryon_requests_reserved
AFTER INSERT ON tryon_requests
BEGIN
  INSERT INTO modal_monthly_budget(usage_month, reserved_cents, spent_cents, cap_cents, updated_at)
  VALUES (NEW.usage_month, NEW.reserved_cents, 0, NEW.monthly_cap_cents, NEW.created_at)
  ON CONFLICT(usage_month) DO UPDATE SET
    reserved_cents = reserved_cents + NEW.reserved_cents,
    cap_cents = MIN(cap_cents, NEW.monthly_cap_cents),
    updated_at = NEW.created_at;
END;

CREATE TRIGGER IF NOT EXISTS tryon_requests_settled
AFTER UPDATE OF status, actual_cents ON tryon_requests
WHEN OLD.status = 'reserved' AND NEW.status IN ('succeeded', 'rejected')
BEGIN
  UPDATE modal_monthly_budget
  SET reserved_cents = MAX(0, reserved_cents - OLD.reserved_cents),
      spent_cents = spent_cents + CASE WHEN NEW.status = 'succeeded' THEN NEW.actual_cents ELSE 0 END,
      updated_at = COALESCE(NEW.completed_at, OLD.created_at)
  WHERE usage_month = OLD.usage_month;
END;
