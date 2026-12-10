def backend_error(message):
    try:
        raise RuntimeError(message)
    except RuntimeError as error:
        return error