"""Data access: each repository wraps one aggregate's queries behind typed methods.

Repositories receive the request's AsyncSession and never commit: the caller owns the
transaction, so one chat turn (several tool calls) commits or rolls back as a unit.
"""
