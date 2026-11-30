# -*- coding: utf-8 -*-

"""
MERIT-LANTERN V1

Relation-aware Shift Memory Loader

Load:

(s,r,o) -> shift score

from:

relation_shift_memory.pkl

"""


import os
import pickle



class ShiftMemory:


    def __init__(
        self,
        path
    ):

        self.memory={}


        if path is None:
            return


        if not os.path.exists(path):

            print(
                "[ShiftMemory] file not found:",
                path
            )

            return



        with open(
            path,
            "rb"
        ) as f:

            self.memory=pickle.load(f)



        print(
            "[ShiftMemory] loaded:",
            len(self.memory),
            "queries"
        )



    def get_candidates(
        self,
        s,
        r,
        topk=50
    ):


        key=(
            int(s),
            int(r)
        )


        candidates=self.memory.get(
            key,
            {}
        )


        if len(candidates)==0:

            return []



        return sorted(
            candidates.items(),
            key=lambda x:x[1],
            reverse=True
        )[:topk]



    def get_score(
        self,
        s,
        r,
        o
    ):


        key=(
            int(s),
            int(r)
        )


        return float(
            self.memory.get(
                key,
                {}
            ).get(
                int(o),
                0.0
            )
        )