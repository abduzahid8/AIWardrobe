CREATE INDEX IF NOT EXISTS tryon_requests_status_created
  ON tryon_requests(status, created_at);

DROP TRIGGER IF EXISTS tryon_requests_settled;
CREATE TRIGGER tryon_requests_settled
AFTER UPDATE OF status, actual_cents ON tryon_requests
WHEN OLD.status IN ('reserved', 'uncertain') AND NEW.status IN ('succeeded', 'rejected')
BEGIN
  UPDATE modal_monthly_budget
  SET reserved_cents = MAX(0, reserved_cents - OLD.reserved_cents),
      spent_cents = spent_cents + CASE WHEN NEW.status = 'succeeded' THEN NEW.actual_cents ELSE 0 END,
      updated_at = COALESCE(NEW.completed_at, OLD.created_at)
  WHERE usage_month = OLD.usage_month;
END;
