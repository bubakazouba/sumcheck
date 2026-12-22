# Entry point: pulls every class together, so `from startertask import *` gives you all of them.
#
# we will make a class for the prover and one for the verifier, where they will perform a sum-check protocol together over a list of 2^n elements, and we will count the number of operations performed by each of them using a Counter object. The prover will perform the sum-check protocol and the verifier will verify the proof. We will use the Counter object to count the number of additions, subtractions, and multiplications performed by each of them.
# the sum check protocol proceeds as follows, first the verifier comes up with a listof 2^n elements, then they compute the MLE of the list
# then they send the list to the prover that also computes the MLE.
# the prover first sends the sum H to the verifier, then they also send a univariate polynomial g1(X)= sum_{x2,...,xn} g(X,x2,...,xn) to the verifier
# then the verifier checks that g1(0)+g1(1)=sum, then they send a random value r1 to the prover, then the prover sends g2(X)=sum_{x3,...,xn} g(r1,X,x3,...,xn) to the verifier
# then the verifier checks that g2(0)+g2(1)=g1(r1), then they send a random value r2 to the prover, and so on until they reach gn(X)=g(r1,r2,...,rn-1,X)
# then the verifier checks that gn(0)+gn(1)=gn-1(rn-1), and finally they send a random value rn to the prover
# and the prover sends g(r1,r2,...,rn) to the verifier, and the verifier checks that g(r1,r2,...,rn)=gn(rn). If all checks pass, then the verifier accepts the proof.

# We will model the verifier as the client and the prover as a server, so the verifier instantiates the requests

from counted_role import CountedRole
from counter import OpCounter
from field_element import Field, FieldElement, FieldLike
from multilinear_polynomial import MultilinearPolynomial
from prover import Prover
from univariate_polynomial import UnivariatePolynomial
from verifier import Verifier

__all__ = [
    "CountedRole",
    "Field",
    "FieldElement",
    "FieldLike",
    "MultilinearPolynomial",
    "OpCounter",
    "Prover",
    "UnivariatePolynomial",
    "Verifier",
]
