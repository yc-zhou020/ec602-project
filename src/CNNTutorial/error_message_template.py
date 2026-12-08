"""Reusable templates for consistent error messages."""


def format_value_error(
    name: str,
    value: object,
    expected: str,
    reason: str | None = None,
)->str:
    """Formated ValueError message

    Describing why the ValueError occurs. Standardize structure of error message.

    Args:
        name: Name of the invalid argument.
        value: Invalid value received from the caller.
        expected: Human-readable description of the accepted value.
        reason: Optional explanation of why the value is invalid.

    Returns:
        A string of error message.
    """
    message = (
        f"Invalid value for {name!r}: "
        f"expected {expected}, got {value!r}."
    )
    if reason is not None:
        message += f" Reason: {reason}."
    return message


def format_type_error(
    name: str,
    value: object,
    expected: str,
    reason: str | None = None,
)->str:
    """Formated TypeError message

    Describing why the TypeError occurs. Standardize structure of error message.

    Args:
        name: Name of the invalid argument.
        value: Invalid argument received from the caller.
        expected: Human-readable description of the accepted argument.
        reason: Optional explanation of why the argument is invalid.

    Returns:
        A consistently formatted message suitable for ``TypeError``.
    """
    message = (
        f"Invalid argument for {name!r}: "
        f"expected {expected}, got {value!r}."
    )
    if reason is not None:
        message += f" Reason: {reason}."
    return message
