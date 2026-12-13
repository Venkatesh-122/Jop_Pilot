"""Data access: each repository wraps one aggregate's queries behind typed methods.

Repositories receive the request's AsyncSession and never commit: the caller owns the
transaction and decides what commits together (see jobpilot/agent/service.py).
"""
