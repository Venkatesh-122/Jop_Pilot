-- Separate database for the integration tests, so running pytest never touches dev data.
-- Owned by POSTGRES_USER, the role that runs this init script.
CREATE DATABASE jobpilot_test;
