-- 005: allow PARTLY_SUPPORTED.
--
-- The first verification sample produced a case the vocabulary could not express
-- honestly: Luther's claim that Jews spit at the name of Jesus during prayer
-- (claims.id 1521). A spitting custom during Aleinu is genuinely attested (Taz,
-- Yoreh De'ah 179:5), but not as described (not at the word "Jesu", not three
-- times, and the intent is contested). Forcing that into CONTRADICTED overstates
-- the refutation; SUPPORTED would launder the distortion. The ledger needs a
-- verdict for "the underlying fact exists, the claim as stated does not hold".

ALTER TABLE claim_verdicts DROP CONSTRAINT IF EXISTS claim_verdicts_verdict_check;
ALTER TABLE claim_verdicts ADD CONSTRAINT claim_verdicts_verdict_check
    CHECK (verdict IN (
        'SUPPORTED',
        'PARTLY_SUPPORTED',
        'CONTRADICTED',
        'UNVERIFIABLE',
        'NO_CONTEMPORANEOUS_SOURCE',
        'INTERNAL_CONTRADICTION',
        'DOCTRINAL',
        'PRESCRIPTION'
    ));
