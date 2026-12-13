class GateDecision(object):
    def __init__(self):
        self.trigger = False
        self.name = None


class SafetyGate(object):
    """Test-only gate: always deny motor activation."""

    def __init__(self, *args, **kwargs):
        pass

    def reset(self):
        pass

    def evaluate(self, *args, **kwargs):
        return GateDecision()


class NullMotor(object):
    """Test-only motor: no hardware connection."""

    def trigger(self, name=None):
        return False

    def safe_off(self):
        return True
