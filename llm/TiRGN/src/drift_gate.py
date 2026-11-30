# -*- coding: utf-8 -*-

"""
MERIT-LANTERN Drift Gate

Load query-level KL drift
and convert into shift activation gate.

"""

import json
import math
import os


class DriftGate:


    def __init__(
        self,
        profile_path,
        threshold=0.3,
        temperature=5.0
    ):

        self.profile={}

        self.threshold=threshold

        self.temperature=temperature


        if (
            profile_path is None
            or
            not os.path.exists(profile_path)
        ):
            print(
                "[DriftGate] profile not found:",
                profile_path
            )
            return



        with open(
            profile_path,
            "r"
        ) as f:

            data=json.load(f)



        for item in data:

            q=item["query"]

            key=(
                int(q["s"]),
                int(q["r"]),
                int(q["t"])
            )

            self.profile[key]=float(
                item["drift"]
            )


        print(
            "[DriftGate] loaded:",
            len(self.profile),
            "queries"
        )



    def get_gate(
        self,
        s,
        r,
        t
    ):

        drift=self.profile.get(
            (
                int(s),
                int(r),
                int(t)
            ),
            0.0
        )


        gate=1.0 / (
            1.0
            +
            math.exp(
                -self.temperature
                *
                (
                    drift
                    -
                    self.threshold
                )
            )
        )


        return float(gate)