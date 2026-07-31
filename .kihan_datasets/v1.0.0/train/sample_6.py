def process(user):
    if user is None:
        return "Denied"
    if not user.is_active:
        return "Denied"
    if not user.has_permission:
        return "Denied"
    return "Success"
