# Trainer_DLAA entry point.
if __package__:
    from . import trainer_common as common
else:
    import trainer_common as common


def parse_args(argv=None):
    return common.parse_args("dlaa", argv)


def train(args):
    return common.train(args, "dlaa")


if __name__ == "__main__":
    train(parse_args())
