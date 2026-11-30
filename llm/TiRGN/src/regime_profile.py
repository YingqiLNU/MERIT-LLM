"""
MERIT-LANTERN V1
Query-level Regime Profile

Implement:
1. Strength
2. Beta-Binomial Novelty
3. KL Drift

Input:
historical events:
(s,r,o,t)

Query:
(sq,rq,tq)

"""

import math
from collections import defaultdict
import numpy as np



class RegimeProfiler:


    def __init__(
        self,
        long_window=100,
        short_window=20,
        alpha=1.0,
        beta=1.0,
        eps=1e-12
    ):

        self.long_window = long_window
        self.short_window = short_window

        self.alpha = alpha
        self.beta = beta

        self.eps = eps



    ################################################
    # Strength
    ################################################

    def strength(
        self,
        count,
        total
    ):

        if total == 0:
            return 0.0

        return count / total



    ################################################
    # Beta-Binomial Novelty
    ################################################

    def novelty(
        self,
        short_count,
        short_total,
        long_count,
        long_total
    ):


        if long_total == 0:
            return 0.0


        # posterior parameters

        a = (
            self.alpha
            +
            long_count
        )


        b = (
            self.beta
            +
            long_total
            -
            long_count
        )


        # expected historical probability

        prior = a/(a+b)


        # recent observation probability

        recent = (
            short_count
            /
            max(short_total,1)
        )


        # surprise

        surprise = abs(
            recent-prior
        )


        # burst magnitude

        burst = math.log(
            1+short_count
        )


        return float(
            surprise*burst
        )



    ################################################
    # KL Drift
    ################################################

    def drift(
        self,
        short_dist,
        long_dist
    ):


        keys=set(
            short_dist.keys()
        ).union(
            long_dist.keys()
        )


        kl=0.0


        for k in keys:


            p=(
                short_dist.get(k,0)
                +
                self.eps
            )

            q=(
                long_dist.get(k,0)
                +
                self.eps
            )


            kl += (
                p *
                math.log(p/q)
            )


        return float(
            max(kl,0)
        )



    ################################################
    # Query Profile
    ################################################


    def profile_query(
        self,
        history,
        subject,
        relation,
        query_time
    ):


        # query centered history

        events=[
            x
            for x in history

            if x[0]==subject
            and x[1]==relation
            and x[3]<query_time
        ]


        events=sorted(
            events,
            key=lambda x:x[3]
        )


        if len(events)==0:

            return {
                "strength":{},
                "novelty":{},
                "drift":0.0,
                "history_size":0
            }



        long_events=events[
            -self.long_window:
        ]


        short_events=events[
            -self.short_window:
        ]



        ################################################
        # object distribution
        ################################################


        long_count=defaultdict(int)

        short_count=defaultdict(int)



        for s,r,o,t in long_events:

            long_count[o]+=1



        for s,r,o,t in short_events:

            short_count[o]+=1



        long_total=sum(
            long_count.values()
        )

        short_total=sum(
            short_count.values()
        )


        strength={}

        novelty={}


        objects=set(
            long_count.keys()
        ).union(
            short_count.keys()
        )


        for o in objects:


            strength[o]=self.strength(
                long_count[o],
                long_total
            )


            novelty[o]=self.novelty(
                short_count[o],
                short_total,
                long_count[o],
                long_total
            )



        ################################################
        # drift
        ################################################


        long_dist={

            k:
            v/max(long_total,1)

            for k,v in long_count.items()

        }


        short_dist={

            k:
            v/max(short_total,1)

            for k,v in short_count.items()

        }


        d=self.drift(
            short_dist,
            long_dist
        )



        return {

            "strength":strength,

            "novelty":novelty,

            "drift":d,

            "history_size":len(events),

            "long_size":len(long_events),

            "short_size":len(short_events)

        }