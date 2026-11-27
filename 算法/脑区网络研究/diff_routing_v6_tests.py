"""Check the frozen Stage-0 MGU and both recruited-group FP32 APIs."""
import diff_routing_v5_tests as v5
import diff_routing_v6_io as io


class Mirror(v5.Mirror):
    def drive_input(self, x, local):
        return x


if __name__ == "__main__":
    v5.main(io=io, mirror_type=Mirror)
