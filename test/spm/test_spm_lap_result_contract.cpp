//----------------------------------------------------------------------------------------------------------------------
///
/// \file       test_spm_lap_result_contract.cpp
/// \brief      Проверки общего контракта результата процедур назначения
///

#include <boost/test/unit_test.hpp>
#include "spm/lap/lap.hpp"

using SPM::LAP::TAssignmentResult;

BOOST_AUTO_TEST_CASE(assignment_procedures_share_result_contract)
{
    const arma::mat cost {{4.0, 1.0}, {2.0, 3.0}};
    using Solver = TAssignmentResult (*)(const arma::mat &, int, SPM::LAP::TSearchParam,
        double, double, arma::ivec &, double &);
    for( Solver solve : {&SPM::LAP::JVCdense, &SPM::LAP::Hungarian, &SPM::LAP::Mack} ) {
        arma::ivec assignment;
        double value = -1.0;
        BOOST_REQUIRE( solve( cost, 2, SPM::LAP::TSearchParam::SP_Min, 1e7, 1e-7,
            assignment, value ) == TAssignmentResult::SolutionFound );
        BOOST_REQUIRE_EQUAL( assignment.n_elem, 2 );
        BOOST_CHECK_EQUAL( assignment[0], 1 );
        BOOST_CHECK_EQUAL( assignment[1], 0 );
        BOOST_CHECK_EQUAL( value, 3.0 );

        BOOST_REQUIRE( solve( arma::mat(0, 0), 0, SPM::LAP::TSearchParam::SP_Min,
            1e7, 1e-7, assignment, value ) == TAssignmentResult::SolutionFound );
        BOOST_CHECK( assignment.empty() );
        BOOST_CHECK_EQUAL( value, 0.0 );
    }
}

BOOST_AUTO_TEST_CASE(greedy_failure_preserves_outputs_and_does_not_prove_infeasibility)
{
    arma::ivec assignment {9, 8};
    double value = 17.0;
    arma::mat vertical(2, 1);
    vertical.col(0) = arma::vec {1.0, 2.0};
    BOOST_CHECK( SPM::LAP::SequentalExtremum( vertical, SPM::LAP::TSearchParam::SP_Min,
        1e7, 1e-7, assignment, value ) == TAssignmentResult::NoSolution );
    BOOST_CHECK_EQUAL( assignment[0], 9 );
    BOOST_CHECK_EQUAL( assignment[1], 8 );
    BOOST_CHECK_EQUAL( value, 17.0 );

    // A full matching exists: (0,1), (1,0). The greedy first choice (0,0) blocks it.
    SPM::Sparse::CMatrixCOO cost;
    cost.coo_val = {1.0, 2.0, 3.0};
    cost.coo_row = {0, 0, 1};
    cost.coo_col = {0, 1, 0};
    BOOST_CHECK( SPM::LAP::SequentalExtremum( cost, SPM::LAP::TSearchParam::SP_Min,
        1e7, 1e-7, assignment, value ) == TAssignmentResult::NoSolution );
    BOOST_CHECK_EQUAL( assignment[0], 9 );
    BOOST_CHECK_EQUAL( assignment[1], 8 );
    BOOST_CHECK_EQUAL( value, 17.0 );
}

BOOST_AUTO_TEST_CASE(greedy_success_and_exhausted_scan_are_explicit)
{
    arma::ivec assignment;
    double value = 0.0;
    BOOST_REQUIRE( SPM::LAP::SequentalExtremum( arma::mat {{4.0, 1.0}, {2.0, 3.0}},
        SPM::LAP::TSearchParam::SP_Min, 1e7, 1e-7, assignment, value )
        == TAssignmentResult::SolutionFound );
    BOOST_CHECK_EQUAL( value, 3.0 );
    const arma::ivec before = assignment;
    BOOST_CHECK( SPM::LAP::SequentalExtremum( arma::mat(2, 2, arma::fill::ones) * 1e7,
        SPM::LAP::TSearchParam::SP_Min, 1e7, 1e-7, assignment, value )
        == TAssignmentResult::NoSolution );
    BOOST_CHECK( arma::all( assignment == before ) );
    BOOST_CHECK_EQUAL( value, 3.0 );
}
