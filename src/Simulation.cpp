// Copyright (c) 2025 Johannes Delport
// This code is licensed under MIT license (see LICENSE for details)

#include "JoSIM/Simulation.hpp"

#include "JoSIM/AnalysisType.hpp"
#include "JoSIM/Components.hpp"
#include "JoSIM/Constants.hpp"
#include "JoSIM/Matrix.hpp"
#include "JoSIM/Model.hpp"
#include "JoSIM/ProgressBar.hpp"
#include "JoSIM/Rng.hpp"
#include "JoSIM/Spread.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <limits>
#include <new>
#include <stdexcept>

using namespace JoSIM;

namespace {
// Local ownership also covers exceptions and retries during construction.
struct KluResources {
    klu_l_symbolic*& symbolic;
    klu_l_numeric*& numeric;
    klu_l_common& common;
    ~KluResources() {
        klu_l_free_numeric(&numeric, &common);
        klu_l_free_symbolic(&symbolic, &common);
    }
};

[[noreturn]] void solver_failure(const klu_l_common& common) {
    if (common.status == KLU_SINGULAR) {
        Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR);
    }
    Errors::simulation_errors(SimulationErrors::SOLVER_FAILURE,
                              "Status " + std::to_string(common.status));
}

void validate_matrix(const Matrix& matrix) {
    const auto n = matrix.branchIndex;
    if (n <= 0 || matrix.rp.size() != static_cast<size_t>(n) + 1
        || matrix.ci.empty() || matrix.ci.size() != matrix.nz.size()
        || matrix.rp.front() != 0 || matrix.rp.back() != static_cast<int64_t>(matrix.nz.size())) {
        Errors::simulation_errors(SimulationErrors::INVALID_MATRIX, "Inconsistent dimensions or empty circuit.");
    }
    for (size_t i = 1; i < matrix.rp.size(); ++i) {
        if (matrix.rp[i] < matrix.rp[i - 1] || matrix.rp[i] > matrix.rp.back()) {
            Errors::simulation_errors(SimulationErrors::INVALID_MATRIX, "Invalid row offsets.");
        }
    }
    for (size_t i = 0; i < matrix.ci.size(); ++i) {
        if (matrix.ci[i] < 0 || matrix.ci[i] >= n || !std::isfinite(matrix.nz[i])) {
            Errors::simulation_errors(SimulationErrors::INVALID_MATRIX, "Invalid column index or non-finite coefficient.");
        }
    }
}

} // namespace

Simulation::Simulation(Input& iObj, Matrix& mObj) {
    while (needsTR_) {
        validate_matrix(mObj);
        // Do generic simulation setup for given step size
        setup(iObj, mObj);
        // Do solver setup
        factorize_lu(mObj);

        // Run transient simulation
        const auto tSimStart = std::chrono::steady_clock::now();
        trans_sim(mObj);
        if (!needsTR_) { finalize_event_trackers(); }
        const double tSimSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tSimStart).count();
        if (!needsTR_ && verb_ >= 1) {
            std::cout << "JoSIM: Transient simulation time: " << tSimSec << " s\n";
        }
        // If step size is too large, reduce and try again
        if (needsTR_) {
            if (!nonlinearInductors_.empty() && nonlinearRetries_++ >= 8) {
                Errors::simulation_errors(SimulationErrors::SOLVER_FAILURE,
                    "Nonlinear inductor timestep retry limit reached (8 reductions): " + nonlinearFailure_);
            }
            reduce_step(iObj, mObj);
        }

        // Do solver cleanup
        free_lu();
    }
}

void Simulation::cosim_initialize(Input& iObj, Matrix& mObj) {
    free_lu();
    cosimMode_ = true;
    firstStepIdx_ = 0;
    setup(iObj, mObj);
    nodal_         = false;
    usePartitions_ = false;
    factorize_lu(mObj);

    b_.assign(std::max(mObj.rp.size(), x_.size()), 0.0);
    if (loadStateFile_.has_value()) {
        load_state(loadStateFile_.value(), mObj);
    } else {
        if (startup_) {
            bool nonZeroInit = hasJJThermalNoise_ || hasResistorThermalNoise_ || hasIndFluxOffset_;
            if (!nonZeroInit) {
                for (const auto& jj : jjs_) {
                    if (jj.model_.phiOff() != 0.0) {
                        nonZeroInit = true;
                        break;
                    }
                }
            }
            if (!nonZeroInit) {
                for (auto& src : mObj.sourcegen) {
                    if (src.stateful() || src.value(-stepSize_) != 0.0 || src.value(0.0) != 0.0) {
                        nonZeroInit = true;
                        break;
                    }
                }
            }
            if (nonZeroInit) {
                const double proposedStartup = 2 * pow(10, (abs(log10(stepSize_)) - 12) * 2 + 1);
                int64_t      startup = proposedStartup >= 1000 ? 1000 : static_cast<int64_t>(proposedStartup);
                if (startup > 1000) { startup = 1000; }
                firstStepIdx_ = -startup;
                for (int64_t i = -startup; i < 0; ++i) {
                    setup_b(mObj, i, i * stepSize_);
                    solve_step(mObj);
                }
            }
        }
        if (hasInitialConditions_) {
            apply_initial_conditions(mObj);
        }
    }

    results.timeAxis.clear();
    results.timeAxis.reserve(static_cast<size_t>(std::max<int64_t>(64, numKeptSteps_)));
    if (!mObj.relevantTraces.empty()) {
        for (const auto& idx : mObj.relevantIndices) {
            if (results.xVector[idx]) {
                results.xVector[idx]->clear();
                results.xVector[idx]->reserve(static_cast<size_t>(std::max<int64_t>(64, numKeptSteps_)));
            }
        }
    }

    save_mna_checkpoint(ckpt_[0], 0);
    cosimLuChanged_ = true;
    cosim_step_one(mObj, 0, 0.0);
    cosim_record_step(mObj, 0, 0.0);
}

void Simulation::cosim_step_one(Matrix& mObj, int64_t stepIdx, double stepTime) {
    needsTR_ = false;
    setup_b(mObj, stepIdx, stepTime);
    solve_step(mObj);
}

void Simulation::cosim_record_step(const Matrix& mObj, int64_t stepIdx, double stepTime) {
    if (stepIdx >= 0 && stepIdx < static_cast<int64_t>(keepStep_.size()) && useDecimation_ && keepStep_[stepIdx] == 0) {
        return;
    }
    const int32_t kSlot = static_cast<int32_t>(results.timeAxis.size());
    results.timeAxis.emplace_back(stepTime);
    if (!mObj.relevantTraces.empty()) {
        for (const auto& j : mObj.relevantIndices) {
            if (eventsOnly_ && j >= 0 && j < static_cast<int64_t>(useEventTracker_.size()) && useEventTracker_[j]) {
                record_inloop_event(j, kSlot, x_[j]);
            } else if (results.xVector[j]) {
                results.xVector[j]->emplace_back(x_[j]);
            }
        }
    }
}

void Simulation::cosim_restore_ckpt(Matrix& mObj, const RollingCheckpoint& ckpt) {
    restore_mna_checkpoint(mObj, ckpt);
    if (needsLU_) {
        refactor_lu(mObj);
        needsLU_ = false;
    }
}

double Simulation::cosim_solve_unit_rhs(Matrix& mObj,
                                        int64_t rhsRow1,
                                        double  rhsVal1,
                                        int64_t rhsRow2,
                                        double  rhsVal2,
                                        int64_t outRow1,
                                        int64_t outRow2) {
    const int64_t nRows = static_cast<int64_t>(mObj.rp.size()) - 1;
    if (nRows <= 0) { return 0.0; }
    std::vector<double> z(static_cast<size_t>(nRows), 0.0);
    if (rhsRow1 >= 0 && rhsRow1 < nRows) { z[static_cast<size_t>(rhsRow1)] += rhsVal1; }
    if (rhsRow2 >= 0 && rhsRow2 < nRows) { z[static_cast<size_t>(rhsRow2)] += rhsVal2; }
#ifdef SLU
    lu.solve(z);
#else
    if (!Symbolic_ || !Numeric_) { return 0.0; }
    klu_l_tsolve(Symbolic_, Numeric_, nRows, 1, z.data(), &Common_);
#endif
    const double v1 = (outRow1 >= 0 && outRow1 < nRows) ? z[static_cast<size_t>(outRow1)] : 0.0;
    const double v2 = (outRow2 >= 0 && outRow2 < nRows) ? z[static_cast<size_t>(outRow2)] : 0.0;
    return v1 - v2;
}

void Simulation::cosim_finish(Matrix& mObj) {
    finalize_event_trackers();
    for (size_t idx = 0; idx < mObj.components.junctionIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.junctionIndices[idx]] = jjs_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.resistorIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.resistorIndices[idx]] = resistors_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.inductorIndices.size(); ++idx) {
        auto& dst = std::get<Inductor>(mObj.components.devices[mObj.components.inductorIndices[idx]]);
        dst.In2_  = inductors_[idx].In2_;
        dst.In3_  = inductors_[idx].In3_;
        dst.In4_  = inductors_[idx].In4_;
    }
    for (size_t idx = 0; idx < mObj.components.capacitorIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.capacitorIndices[idx]] = capacitors_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.txIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.txIndices[idx]] = txlines_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.vsIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.vsIndices[idx]] = vsources_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.psIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.psIndices[idx]] = psources_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.ccvsIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.ccvsIndices[idx]] = ccvss_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.vccsIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.vccsIndices[idx]] = vccss_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.nanowireIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.nanowireIndices[idx]] = nanowires_[idx];
    }
}

void Simulation::factorize(Matrix& mObj) {
    mObj.create_nz();
    validate_matrix(mObj);
    klu_l_free_numeric(&Numeric_, &Common_);
    Numeric_ = klu_l_factor(mObj.rp.data(), mObj.ci.data(), mObj.nz.data(), Symbolic_, &Common_);
    if (!Numeric_) { solver_failure(Common_); }
    needsLU_ = false;
}

void Simulation::setup(Input& iObj, Matrix& mObj) {
    // Simulation setup
    matrix_ = &mObj;
    input_                   = &iObj;
    simSize_                 = iObj.transSim.simsize();
    // Per-step schedules and histories are sized by the step count: refuse an impossible one up front
    // (upstream 3.0 reports this instead of throwing from an allocation).
    if (simSize_ < 0 || static_cast<uint64_t>(simSize_) > std::vector<double>().max_size() / 2) {
        Errors::simulation_errors(SimulationErrors::STORAGE_ALLOCATION_FAILED, std::to_string(simSize_));
    }
    atyp_                    = iObj.argAnal;
    minOut_                  = iObj.argMin;
    parallel_                = iObj.argPar;
    gpu_                     = iObj.argGpu;
    gpuMode_                 = iObj.argGpuMode;
    nodal_                   = iObj.argNodal;
    nodalLevel_              = iObj.argNodalLevel;
    nodalActive_             = false;
    bypass_                  = iObj.argBypass;
    bypassTol_               = iObj.argBypassTol;
#ifdef JOSIM_CUDA
    if (gpu_) { CudaPartitionSolver::warmup_device(); }
#endif
    fixedStep_               = iObj.argFixedStep;
    warnStep_                = iObj.argWarnStep;
    rollbackMode_            = iObj.argRollback;
    verb_                    = iObj.argVerb;
    mcRuns_                  = std::max<int64_t>(1, iObj.argMcRuns);
    results.mcRuns           = 1;
    results.mcNumRows        = 0;
    results.mcNumKeptSteps   = 0;
    results.mcRowToSlot.clear();
    results.mcTraceOut.clear();
    correctorIter_           = iObj.argCorrector;
    correctorTol_            = iObj.argCorrectorTol;
    saveStateFile_           = iObj.saveStateFile;
    loadStateFile_           = iObj.loadStateFile;
    offendingJJ_.clear();
    hasJJThermalNoise_       = false;
    hasResistorThermalNoise_ = false;
    needsLU_                 = false;
    needsTR_                 = false;
    stepSize_                = iObj.transSim.tstep();
    baseStepSize_            = stepSize_;
    subSteps_                = 1;
    subStepIdx_              = 0;
    ckpt_[0].valid           = false;
    ckpt_[1].valid           = false;
    prstep_                  = iObj.transSim.prstep();
    prstart_                 = iObj.transSim.prstart();
    startup_                 = iObj.transSim.startup();

    // Populate contiguous homogeneous device arrays for cache-friendly hot loops
    jjs_.clear();
    jjs_.reserve(mObj.components.junctionIndices.size());
    for (const auto& idx : mObj.components.junctionIndices) {
        const auto& jj = std::get<JJ>(mObj.components.devices[idx]);
        if (jj.thermalNoise) { hasJJThermalNoise_ = true; }
        jjs_.push_back(jj);
    }

    resistors_.clear();
    resistors_.reserve(mObj.components.resistorIndices.size());
    for (const auto& idx : mObj.components.resistorIndices) {
        const auto& res = std::get<Resistor>(mObj.components.devices[idx]);
        if (res.thermalNoise) { hasResistorThermalNoise_ = true; }
        resistors_.push_back(res);
    }

    std::unordered_map<int64_t, int64_t> indIdxMap;
    indIdxMap.reserve(mObj.components.inductorIndices.size());
    inductors_.clear();
    inductors_.reserve(mObj.components.inductorIndices.size());
    for (int64_t i = 0; i < static_cast<int64_t>(mObj.components.inductorIndices.size()); ++i) {
        int64_t devIdx    = mObj.components.inductorIndices[i];
        indIdxMap[devIdx] = i;
        inductors_.push_back(std::get<Inductor>(mObj.components.devices[devIdx]));
    }
    for (auto& ind : inductors_) {
        for (auto& m : ind.mutualInductances_) { m.first = indIdxMap.at(m.first); }
    }

    capacitors_.clear();
    capacitors_.reserve(mObj.components.capacitorIndices.size());
    for (const auto& idx : mObj.components.capacitorIndices) {
        capacitors_.push_back(std::get<Capacitor>(mObj.components.devices[idx]));
    }

    txlines_.clear();
    txlines_.reserve(mObj.components.txIndices.size());
    for (const auto& idx : mObj.components.txIndices) {
        txlines_.push_back(std::get<TransmissionLine>(mObj.components.devices[idx]));
    }

    vsources_.clear();
    vsources_.reserve(mObj.components.vsIndices.size());
    for (const auto& idx : mObj.components.vsIndices) {
        vsources_.push_back(std::get<VoltageSource>(mObj.components.devices[idx]));
    }

    psources_.clear();
    psources_.reserve(mObj.components.psIndices.size());
    for (const auto& idx : mObj.components.psIndices) {
        psources_.push_back(std::get<PhaseSource>(mObj.components.devices[idx]));
    }

    ccvss_.clear();
    ccvss_.reserve(mObj.components.ccvsIndices.size());
    for (const auto& idx : mObj.components.ccvsIndices) {
        ccvss_.push_back(std::get<CCVS>(mObj.components.devices[idx]));
    }

    vccss_.clear();
    vccss_.reserve(mObj.components.vccsIndices.size());
    for (const auto& idx : mObj.components.vccsIndices) {
        vccss_.push_back(std::get<VCCS>(mObj.components.devices[idx]));
    }

    const size_t nCS = mObj.components.currentsources.size();
    csSameAsPrev_.assign(nCS, 0);
    for (size_t k = 1; k < nCS; ++k) {
        const auto& fPrev = mObj.sourcegen[mObj.components.currentsources[k - 1].sourceIndex_];
        const auto& fCurr = mObj.sourcegen[mObj.components.currentsources[k].sourceIndex_];
        if (fCurr.same_waveform_as(fPrev)) { csSameAsPrev_[k] = 1; }
    }

    nanowires_.clear();
    nanowires_.reserve(mObj.components.nanowireIndices.size());
    for (const auto& idx : mObj.components.nanowireIndices) {
        Nanowire nw = std::get<Nanowire>(mObj.components.devices[idx]);
        if (!nw.gateDevLabel_.empty()) {
            auto gIt = mObj.components.deviceMap.find(nw.gateDevLabel_);
            if (gIt != mObj.components.deviceMap.end()) {
                std::visit(
                        [&](const auto& gdev) {
                            if (gdev.indexInfo.currentIndex_.has_value()) {
                                nw.gateCurIndex_ = gdev.indexInfo.currentIndex_.value();
                            }
                        },
                        mObj.components.devices.at(gIt->second));
            } else {
                auto csIt = mObj.components.csMap.find(nw.gateDevLabel_);
                if (csIt != mObj.components.csMap.end()) {
                    nw.gateSourceIndex_ = static_cast<int64_t>(
                            mObj.components.currentsources.at(csIt->second).sourceIndex_);
                } else {
                    Errors::invalid_component_errors(
                            ComponentErrors::INVALID_COMPONENT_DECLARATION,
                            nw.netlistInfo.label_ + " GATE=" + nw.gateDevLabel_);
                }
            }
        }
        nanowires_.push_back(std::move(nw));
    }

    hasIndFluxOffset_     = false;
    hasInitialConditions_ = !iObj.initialConditions.empty();
    for (const auto& spec : iObj.initialConditions) {
        if (spec.kind == IcTargetKind::BRANCH_CURRENT) {
            for (auto& ind : inductors_) {
                if (ind.netlistInfo.label_ == spec.target) {
                    ind.icCurrent_ = spec.value;
                    ind.In2_ = ind.In3_ = ind.In4_ = spec.value;
                    if (atyp_ == AnalysisType::Phase && ind.phiOffset_ == 0.0) {
                        ind.phiOffset_ = -(ind.netlistInfo.value_ / Constants::SIGMA) * spec.value;
                    }
                    break;
                }
            }
        } else if (spec.kind == IcTargetKind::DEV_PHASE) {
            bool matchedDev = false;
            for (auto& jj : jjs_) {
                if (jj.netlistInfo.label_ == spec.target) {
                    jj.icPhase_ = spec.value;
                    matchedDev  = true;
                    break;
                }
            }
            if (!matchedDev) {
                for (auto& cap : capacitors_) {
                    if (cap.netlistInfo.label_ == spec.target) {
                        cap.icPhase_ = spec.value;
                        break;
                    }
                }
            }
        } else if (spec.kind == IcTargetKind::DEV_VOLTAGE) {
            bool matchedDev = false;
            for (auto& jj : jjs_) {
                if (jj.netlistInfo.label_ == spec.target) {
                    jj.icVoltage_ = spec.value;
                    matchedDev    = true;
                    break;
                }
            }
            if (!matchedDev) {
                for (auto& cap : capacitors_) {
                    if (cap.netlistInfo.label_ == spec.target) {
                        cap.icVoltage_ = spec.value;
                        break;
                    }
                }
            }
        }
    }
    for (const auto& ind : inductors_) {
        if (ind.phiOffset_ != 0.0) { hasIndFluxOffset_ = true; }
        if (ind.icCurrent_.has_value()) { hasInitialConditions_ = true; }
    }
    for (const auto& jj : jjs_) {
        if (jj.icPhase_.has_value() || jj.icVoltage_.has_value()) { hasInitialConditions_ = true; }
    }
    for (const auto& cap : capacitors_) {
        if (cap.icVoltage_.has_value() || cap.icPhase_.has_value()) { hasInitialConditions_ = true; }
    }
    if (hasIndFluxOffset_ || hasInitialConditions_ || !nanowires_.empty()) {
        nodal_ = false;
        gpu_   = false;
    }

    // Upstream 3.x devices (GC=/ICNOISE= junctions, ALPHA= inductors, capacitor IC=, noise waveforms in sources)
    // run in the MNA loop below; the nodal, partitioned and GPU solvers do not model them and are not used.
    jjScaled_ = false;
    for (const auto& jj : jjs_) {
        if (jj.gateIndex_ || jj.icNoise) { jjScaled_ = true; }
    }
    jjScale_.assign(jjScaled_ ? jjs_.size() : 0, 1.0);
    nonlinearInductors_.clear();
    nonlinearNz_.clear();
    nonlinearFailure_ = "junction phase advance or nonlinear convergence";
    {
        // CSR position of each nonlinear inductor's self term: Matrix::create_nz lays out the node connections,
        // then every device's nonzeros in device order.
        int64_t offset = 0;
        for (const auto& row : mObj.nc) { offset += static_cast<int64_t>(row.size()); }
        std::unordered_map<int64_t, int64_t> selfNz;
        for (size_t d = 0; d < mObj.components.devices.size(); ++d) {
            std::visit(
                    [&](const auto& device) {
                        if constexpr (std::is_same_v<std::decay_t<decltype(device)>, Inductor>) {
                            if (device.alpha_ > 0) {
                                selfNz[static_cast<int64_t>(d)] = offset + static_cast<int64_t>(device.self_index());
                            }
                        }
                        offset += static_cast<int64_t>(device.matrixInfo.nonZeros_.size());
                    },
                    mObj.components.devices[d]);
        }
        for (size_t k = 0; k < mObj.components.inductorIndices.size(); ++k) {
            auto found = selfNz.find(mObj.components.inductorIndices[k]);
            if (found == selfNz.end()) { continue; }
            if (found->second >= static_cast<int64_t>(mObj.nz.size())
                || mObj.nz[found->second] != inductors_[k].matrixInfo.nonZeros_.at(inductors_[k].self_index())) {
                Errors::simulation_errors(SimulationErrors::INVALID_MATRIX, "Nonlinear inductor matrix entry not found");
            }
            nonlinearInductors_.push_back(static_cast<int64_t>(k));
            nonlinearNz_.push_back(found->second);
        }
    }
    hasCapacitorIC_ = false;
    for (const auto& cap : capacitors_) {
        if (cap.initialVoltage_) { hasCapacitorIC_ = true; }
    }
    bool statefulSource = false;
    for (const auto& src : mObj.sourcegen) {
        if (src.stateful()) { statefulSource = true; }
    }
    hasNoiseState_ = hasJJThermalNoise_ || hasResistorThermalNoise_ || statefulSource;
    for (const auto& jj : jjs_) {
        if (jj.icNoise) { hasNoiseState_ = true; }
    }
    mnaOnly_ = jjScaled_ || !nonlinearInductors_.empty() || hasCapacitorIC_ || statefulSource;
    if (mnaOnly_) {
        nodal_ = false;
        gpu_   = false;
    }
    // The initial state of capacitor IC= is solved for the nominal devices; Monte Carlo trials would start from it.
    if (hasCapacitorIC_ && (mcRuns_ > 1 || iObj.argMcRuns > 1)) {
        std::cout << "JoSIM: Monte Carlo batches are not available with capacitor IC=; running one trial.\n";
        mcRuns_ = 1;
    }

    if (iObj.argMargins || iObj.argSens) {
        expand_margin_targets(iObj, mObj);
        mcRuns_ = std::max<int64_t>(1, iObj.argMcRuns);
    }

    // Determine whether in-loop print windowing / decimation can be used
    mcEventTrackers_.clear();
    const bool autoMcEventsOnly = (mcRuns_ > 1) && (iObj.argMargins || iObj.argSens)
                                  && !iObj.cli_output_file.has_value() && iObj.output_files.empty()
                                  && iObj.measurements.empty() && !iObj.argSweep;
    eventsOnly_ = (iObj.argEventsOnly || autoMcEventsOnly) && !mObj.relevantTraces.empty()
                  && (iObj.transSim.prfirwindow() <= 0.0) && (atyp_ == AnalysisType::Phase) && !gpu_
                  && (mcRuns_ <= 1 || nodal_);
    eventMetrics_  = iObj.argEventMetrics;
    useDecimation_ = false;
    keepStep_.clear();
    results.printIndices.clear();
    int64_t reserveSteps = simSize_;
    if (iObj.argDecimate && iObj.transSim.prfirwindow() <= 0.0
        && (eventsOnly_ || prstart_ > 0.0 || prstep_ > stepSize_ * (1.0 + 1e-9))) {
        bool needsFullHistoryPhase = false;
        bool needsBDF2Lookback     = false;
        for (const auto& tr : mObj.relevantTraces) {
            const bool isJJ = (tr.deviceLabel.has_value() && tr.deviceLabel->size() > 3 && tr.deviceLabel->at(3) == 'B'
                               && tr.variableIndex.has_value());
            if (atyp_ == AnalysisType::Voltage && tr.storageType == StorageType::Phase && !isJJ) {
                needsFullHistoryPhase = true;
            }
            if (!eventsOnly_ && atyp_ == AnalysisType::Phase && tr.storageType == StorageType::Voltage && !isJJ) {
                needsBDF2Lookback = true;
            }
        }
        if (!needsFullHistoryPhase && simSize_ > 0) {
            // Print points k: the first step at or after prstart + k prstep, with a tolerance of a few ulps of
            // time so that exact grid ties land consistently (upstream e6e0cbf; matches Output::write_output).
            const auto reaches = [&](double sample, double requested) {
                const double scale = std::max({std::abs(sample), std::abs(requested), stepSize_});
                return sample >= requested - 8 * std::numeric_limits<double>::epsilon() * scale;
            };
            std::vector<int64_t> printSteps;
            int64_t              firstStep = -1;
            for (int64_t i = 0; i < simSize_; ++i) {
                if (reaches(i * stepSize_, prstart_)) {
                    firstStep = i;
                    printSteps.push_back(i);
                    break;
                }
            }
            if (firstStep != -1) {
                int64_t printPoint     = 1;
                double  nextPrintPoint = std::fma(static_cast<double>(printPoint), prstep_, prstart_);
                for (int64_t i = firstStep + 1; i < simSize_; ++i) {
                    if (reaches(i * stepSize_, nextPrintPoint)) {
                        printSteps.push_back(i);
                        ++printPoint;
                        nextPrintPoint = std::fma(static_cast<double>(printPoint), prstep_, prstart_);
                    }
                }
            }
            keepStep_.assign(static_cast<size_t>(simSize_), 0);
            for (int64_t p : printSteps) {
                keepStep_[p] = 2; // 2 = print point (and kept)
                if (needsBDF2Lookback) {
                    if (p >= 1 && keepStep_[p - 1] == 0) { keepStep_[p - 1] = 1; }
                    if (p >= 2 && keepStep_[p - 2] == 0) { keepStep_[p - 2] = 1; }
                }
            }
            int64_t keptCount = 0;
            results.printIndices.reserve(printSteps.size());
            for (int64_t i = 0; i < simSize_; ++i) {
                if (keepStep_[i] != 0) {
                    if (keepStep_[i] == 2) { results.printIndices.push_back(keptCount); }
                    ++keptCount;
                }
            }
            if (keptCount < simSize_ || (eventsOnly_ && keptCount <= simSize_)) {
                useDecimation_ = true;
                reserveSteps   = keptCount;
            } else {
                keepStep_.clear();
                results.printIndices.clear();
            }
        }
    }

    numKeptSteps_ = reserveSteps;
    keptSlot_.assign(static_cast<size_t>(simSize_), -1);
    if (useDecimation_) {
        int32_t slot = 0;
        for (int64_t i = 0; i < simSize_; ++i) {
            if (keepStep_[i] != 0) { keptSlot_[i] = slot++; }
        }
    } else {
        for (int64_t i = 0; i < simSize_; ++i) { keptSlot_[i] = static_cast<int32_t>(i); }
    }

    b_.assign(mObj.rp.size(), 0.0);
    x_.assign(mObj.rp.size(), 0.0);
    if (!mObj.relevantTraces.empty()) {
        results.xVector.resize(mObj.branchIndex);
        for (const auto& i : mObj.relevantIndices) {
            results.xVector.at(i).emplace();
        }
    } else if (cosimMode_) {
        results.xVector.resize(mObj.branchIndex);
    } else {
        results.xVector.resize(mObj.branchIndex, std::vector<double>(0));
    }

    // Pre-start phase histories for the voltage <-> phase output conversion (upstream 3.0), filled by the startup
    // steps; applied current-source samples are recorded on the reference path.
    results.sourceCurrents.clear();
    results.phaseBefore.clear();
    lastSrcVal_.clear();
    {
        const auto capture_source = [&](const RelevantTrace& trace) {
            if (trace.storageType == StorageType::Current && trace.sourceIndex) {
                if (results.sourceCurrents.empty()) { results.sourceCurrents.resize(mObj.sourcegen.size()); }
                results.sourceCurrents.at(trace.sourceIndex.value()).emplace();
            }
        };
        for (const auto& trace : mObj.relevantTraces) {
            capture_source(trace);
            if (trace.subtract) { capture_source(*trace.subtract); }
        }
        if (!results.sourceCurrents.empty()) { lastSrcVal_.assign(mObj.sourcegen.size(), 0.0); }
    }
    {
        const auto converted     = atyp_ == AnalysisType::Phase ? StorageType::Voltage : StorageType::Phase;
        const auto capture_phase = [&](const RelevantTrace& trace) {
            if (trace.storageType == converted && !trace.variableIndex) {
                if (trace.index1) { results.phaseBefore.emplace(trace.index1.value(), std::array<double, 2>{}); }
                if (trace.index2) { results.phaseBefore.emplace(trace.index2.value(), std::array<double, 2>{}); }
            }
        };
        if (mObj.relevantTraces.empty()) {
            for (const auto& node : mObj.nm) { results.phaseBefore.emplace(node.second, std::array<double, 2>{}); }
        } else {
            for (const auto& trace : mObj.relevantTraces) {
                capture_phase(trace);
                if (trace.subtract) { capture_phase(*trace.subtract); }
            }
        }
    }

    init_event_trackers(mObj);
    if (!hasIndFluxOffset_ && !hasInitialConditions_ && nanowires_.empty() && !mnaOnly_) {
        setup_partitions(mObj);
    }
}

void Simulation::apply_initial_conditions(Matrix& mObj) {
    if (!input_) { return; }
    std::unordered_map<int64_t, double> nodeInitV;
    std::unordered_map<int64_t, double> nodeInitP;

    for (const auto& spec : input_->initialConditions) {
        auto it = mObj.nm.find(spec.target);
        if (it == mObj.nm.end()) { continue; }
        const int64_t nIdx = it->second;
        if (nIdx < 0 || nIdx >= static_cast<int64_t>(x_.size())) { continue; }
        if (spec.kind == IcTargetKind::NODE_VOLTAGE || spec.kind == IcTargetKind::DEV_VOLTAGE) {
            nodeInitV[nIdx] = spec.value;
            if (atyp_ == AnalysisType::Voltage) { x_[nIdx] = spec.value; }
        } else if (spec.kind == IcTargetKind::NODE_PHASE || spec.kind == IcTargetKind::DEV_PHASE) {
            nodeInitP[nIdx] = spec.value;
            if (atyp_ == AnalysisType::Phase) { x_[nIdx] = spec.value; }
        }
    }

    for (const auto& jj : jjs_) {
        const auto& pos = jj.indexInfo.posIndex_;
        const auto& neg = jj.indexInfo.negIndex_;
        if (jj.icPhase_.has_value()) {
            if (pos && !neg && nodeInitP.count(*pos) == 0) {
                nodeInitP[*pos] = jj.icPhase_.value();
                if (atyp_ == AnalysisType::Phase) { x_[*pos] = jj.icPhase_.value(); }
            } else if (!pos && neg && nodeInitP.count(*neg) == 0) {
                nodeInitP[*neg] = -jj.icPhase_.value();
                if (atyp_ == AnalysisType::Phase) { x_[*neg] = -jj.icPhase_.value(); }
            }
        }
        if (jj.icVoltage_.has_value()) {
            if (pos && !neg && nodeInitV.count(*pos) == 0) {
                nodeInitV[*pos] = jj.icVoltage_.value();
                if (atyp_ == AnalysisType::Voltage) { x_[*pos] = jj.icVoltage_.value(); }
            } else if (!pos && neg && nodeInitV.count(*neg) == 0) {
                nodeInitV[*neg] = -jj.icVoltage_.value();
                if (atyp_ == AnalysisType::Voltage) { x_[*neg] = -jj.icVoltage_.value(); }
            }
        }
    }

    for (const auto& cap : capacitors_) {
        const auto& pos = cap.indexInfo.posIndex_;
        const auto& neg = cap.indexInfo.negIndex_;
        if (cap.icPhase_.has_value()) {
            if (pos && !neg && nodeInitP.count(*pos) == 0) {
                nodeInitP[*pos] = cap.icPhase_.value();
                if (atyp_ == AnalysisType::Phase) { x_[*pos] = cap.icPhase_.value(); }
            } else if (!pos && neg && nodeInitP.count(*neg) == 0) {
                nodeInitP[*neg] = -cap.icPhase_.value();
                if (atyp_ == AnalysisType::Phase) { x_[*neg] = -cap.icPhase_.value(); }
            }
        }
        if (cap.icVoltage_.has_value()) {
            if (pos && !neg && nodeInitV.count(*pos) == 0) {
                nodeInitV[*pos] = cap.icVoltage_.value();
                if (atyp_ == AnalysisType::Voltage) { x_[*pos] = cap.icVoltage_.value(); }
            } else if (!pos && neg && nodeInitV.count(*neg) == 0) {
                nodeInitV[*neg] = -cap.icVoltage_.value();
                if (atyp_ == AnalysisType::Voltage) { x_[*neg] = -cap.icVoltage_.value(); }
            }
        }
    }

    auto diff_p = [&](const int_o& pos, const int_o& neg) -> double {
        if (atyp_ == AnalysisType::Phase) {
            return (pos ? x_[*pos] : 0.0) - (neg ? x_[*neg] : 0.0);
        }
        const double pPos = (pos && nodeInitP.count(*pos)) ? nodeInitP[*pos] : 0.0;
        const double pNeg = (neg && nodeInitP.count(*neg)) ? nodeInitP[*neg] : 0.0;
        return pPos - pNeg;
    };
    auto diff_v = [&](const int_o& pos, const int_o& neg) -> double {
        if (atyp_ == AnalysisType::Voltage) {
            return (pos ? x_[*pos] : 0.0) - (neg ? x_[*neg] : 0.0);
        }
        const double vPos = (pos && nodeInitV.count(*pos)) ? nodeInitV[*pos] : 0.0;
        const double vNeg = (neg && nodeInitV.count(*neg)) ? nodeInitV[*neg] : 0.0;
        return vPos - vNeg;
    };

    for (auto& jj : jjs_) {
        const double p0   = jj.icPhase_.value_or(diff_p(jj.indexInfo.posIndex_, jj.indexInfo.negIndex_));
        const double v0   = jj.icVoltage_.value_or(diff_v(jj.indexInfo.posIndex_, jj.indexInfo.negIndex_));
        const double dPhi = (stepSize_ / Constants::SIGMA) * v0;
        jj.pn1_           = p0;
        jj.pn2_           = p0 - dPhi;
        jj.pn3_           = p0 - 2.0 * dPhi;
        jj.pn4_           = p0 - 3.0 * dPhi;
        jj.phi0_          = p0;
        jj.vn1_ = jj.vn2_ = jj.vn3_ = jj.vn4_ = jj.vn5_ = jj.vn6_ = v0;
        if (atyp_ == AnalysisType::Voltage) {
            x_[jj.variableIndex_] = p0;
        } else {
            x_[jj.variableIndex_] = v0;
        }
    }

    for (auto& cap : capacitors_) {
        const double p0 = cap.icPhase_.value_or(diff_p(cap.indexInfo.posIndex_, cap.indexInfo.negIndex_));
        const double v0 = cap.icVoltage_.value_or(diff_v(cap.indexInfo.posIndex_, cap.indexInfo.negIndex_));
        if (atyp_ == AnalysisType::Voltage) {
            cap.pn1_ = cap.pn2_ = cap.pn3_ = cap.pn4_ = cap.pn5_ = cap.pn6_ = cap.pn7_ = v0;
        } else {
            const double dPhi = (stepSize_ / Constants::SIGMA) * v0;
            cap.pn1_          = p0;
            cap.pn2_          = p0 - dPhi;
            cap.pn3_          = p0 - 2.0 * dPhi;
            cap.pn4_          = p0 - 3.0 * dPhi;
            cap.pn5_          = cap.pn3_;
            cap.pn6_          = cap.pn4_;
            cap.pn7_          = cap.pn4_;
        }
    }

    if (atyp_ == AnalysisType::Phase) {
        for (auto& res : resistors_) {
            const double p0   = diff_p(res.indexInfo.posIndex_, res.indexInfo.negIndex_);
            const double v0   = diff_v(res.indexInfo.posIndex_, res.indexInfo.negIndex_);
            const double dPhi = (stepSize_ / Constants::SIGMA) * v0;
            res.pn1_          = p0;
            res.pn2_          = p0 - dPhi;
            res.pn3_          = p0 - 2.0 * dPhi;
            res.pn4_          = p0 - 3.0 * dPhi;
        }
    }

    for (auto& ind : inductors_) {
        if (ind.icCurrent_.has_value()) {
            const double i0                        = ind.icCurrent_.value();
            x_[ind.indexInfo.currentIndex_.value()] = i0;
            ind.In2_ = ind.In3_ = ind.In4_ = i0;
        }
    }
}

void Simulation::init_event_trackers(const Matrix& mObj) {
    useEventTracker_.clear();
    eventTrackers_.clear();
    if (!eventsOnly_ || mObj.relevantTraces.empty()) { return; }

    useEventTracker_.assign(static_cast<size_t>(mObj.branchIndex), 0);
    eventTrackers_.resize(static_cast<size_t>(mObj.branchIndex));

    std::vector<int32_t> rowRefCount(static_cast<size_t>(mObj.branchIndex), 0);
    for (const auto& tr : mObj.relevantTraces) {
        if (tr.index1 && *tr.index1 >= 0 && *tr.index1 < mObj.branchIndex) { ++rowRefCount[*tr.index1]; }
        if (tr.index2 && *tr.index2 >= 0 && *tr.index2 < mObj.branchIndex) { ++rowRefCount[*tr.index2]; }
        if (tr.variableIndex && *tr.variableIndex >= 0 && *tr.variableIndex < mObj.branchIndex) {
            ++rowRefCount[*tr.variableIndex];
        }
    }

    for (size_t tIdx = 0; tIdx < mObj.relevantTraces.size(); ++tIdx) {
        const auto& tr = mObj.relevantTraces[tIdx];
        if (tr.storageType != StorageType::Phase) { continue; }
        int64_t singleRow = -1;
        int32_t sign      = 1;
        if (tr.variableIndex.has_value() && !tr.index1.has_value() && !tr.index2.has_value()) {
            singleRow = *tr.variableIndex;
            sign      = 1;
        } else if (tr.index1.has_value() && !tr.index2.has_value() && !tr.variableIndex.has_value()) {
            singleRow = *tr.index1;
            sign      = 1;
        } else if (!tr.index1.has_value() && tr.index2.has_value() && !tr.variableIndex.has_value()) {
            singleRow = *tr.index2;
            sign      = -1;
        }
        if (singleRow >= 0 && singleRow < mObj.branchIndex && rowRefCount[singleRow] == 1) {
            useEventTracker_[singleRow]       = 1;
            eventTrackers_[singleRow].traceId = static_cast<int32_t>(tIdx);
            eventTrackers_[singleRow].sign    = sign;
            eventTrackers_[singleRow].init_metrics(eventMetrics_);
        }
    }
}

void Simulation::finalize_event_trackers() {
    if (!eventsOnly_ || eventMetrics_ == 0u) { return; }
    for (size_t r = 0; r < eventTrackers_.size(); ++r) {
        if (r < useEventTracker_.size() && useEventTracker_[r]) {
            eventTrackers_[r].finalize(eventMetrics_);
        }
    }
}

void Simulation::setup_partitions(Matrix& mObj) {
#ifndef SLU
    usePartitions_ = false;
    windowSize_    = 0;
    partitions_.clear();
    jjPartIdx_.clear();
    jjPartNzIdx_.clear();
    resPartIdx_.clear();
    resPartNzIdx_.clear();
    capPartIdx_.clear();
    capPartNzIdx_.clear();
    indPartIdx_.clear();
    indPartNzIdx_.clear();
    indMutPartNzIdx_.clear();
#ifdef JOSIM_CUDA
    cudaSolver_.reset();
#endif
    const int64_t N = static_cast<int64_t>(mObj.rp.size()) - 1;
    if (nodal_ && (!gpu_ || mcRuns_ <= 1)) { return; }
    if (gpu_ && gpuMode_ >= 2 && mcRuns_ <= 1) { return; }
    if (N < 32 && mcRuns_ <= 1) { return; }
    if (N < 4) { return; }

    struct SplitRailInfo {
        int64_t              vsIdx;
        int64_t              nodeRow;
        int64_t              curRow;
        std::vector<int64_t> parts;
    };
    std::vector<SplitRailInfo> splitRails;
    std::vector<int64_t>       rowToRailIdx(N, -1);

    std::vector<int64_t> colCount(N, 0);
    for (int64_t r = 0; r < N; ++r) {
        const int64_t rowStart = mObj.rp[r];
        const int64_t rowEnd   = mObj.rp[r + 1];
        if (rowStart == rowEnd) { return; } // Singular empty row; let standard KLU handle error
        for (int64_t k = rowStart; k < rowEnd; ++k) {
            const int64_t c = mObj.ci[k];
            if (c >= 0 && c < N) { ++colCount[c]; }
        }
    }

    if (!hasJJThermalNoise_ && !hasResistorThermalNoise_ && correctorIter_ == 0 && !saveStateFile_.has_value()
        && !loadStateFile_.has_value() && !mObj.relevantTraces.empty()) {
        std::vector<bool> noSplitRow(N, false);
        for (int64_t r : mObj.relevantIndices) {
            if (r >= 0 && r < N) { noSplitRow[r] = true; }
        }
        for (const auto& cs : mObj.components.currentsources) {
            if (cs.indexInfo.posIndex_) { noSplitRow[cs.indexInfo.posIndex_.value()] = true; }
            if (cs.indexInfo.negIndex_) { noSplitRow[cs.indexInfo.negIndex_.value()] = true; }
        }
        for (const auto& ps : psources_) {
            if (ps.indexInfo.posIndex_) { noSplitRow[ps.indexInfo.posIndex_.value()] = true; }
            if (ps.indexInfo.negIndex_) { noSplitRow[ps.indexInfo.negIndex_.value()] = true; }
        }
        for (const auto& ccvs : ccvss_) {
            if (ccvs.indexInfo.posIndex_) { noSplitRow[ccvs.indexInfo.posIndex_.value()] = true; }
            if (ccvs.indexInfo.negIndex_) { noSplitRow[ccvs.indexInfo.negIndex_.value()] = true; }
            if (ccvs.posIndex2_) { noSplitRow[ccvs.posIndex2_.value()] = true; }
            if (ccvs.negIndex2_) { noSplitRow[ccvs.negIndex2_.value()] = true; }
        }
        for (const auto& vccs : vccss_) {
            if (vccs.indexInfo.posIndex_) { noSplitRow[vccs.indexInfo.posIndex_.value()] = true; }
            if (vccs.indexInfo.negIndex_) { noSplitRow[vccs.indexInfo.negIndex_.value()] = true; }
            if (vccs.posIndex2_) { noSplitRow[vccs.posIndex2_.value()] = true; }
            if (vccs.negIndex2_) { noSplitRow[vccs.negIndex2_.value()] = true; }
        }
        std::vector<int64_t> vsCountOnNode(N, 0);
        for (const auto& vs : vsources_) {
            if (vs.indexInfo.posIndex_) { ++vsCountOnNode[vs.indexInfo.posIndex_.value()]; }
            if (vs.indexInfo.negIndex_) { ++vsCountOnNode[vs.indexInfo.negIndex_.value()]; }
        }

        for (size_t vIdx = 0; vIdx < vsources_.size(); ++vIdx) {
            const auto&      vs = vsources_[vIdx];
            const NodeConfig nc = vs.indexInfo.nodeConfig_;
            if (nc != NodeConfig::POSGND && nc != NodeConfig::GNDNEG) { continue; }
            const int64_t r_v = (nc == NodeConfig::POSGND) ? vs.indexInfo.posIndex_.value()
                                                           : vs.indexInfo.negIndex_.value();
            const int64_t c_v = vs.indexInfo.currentIndex_.value();
            if (r_v < 0 || r_v >= N || c_v < 0 || c_v >= N) { continue; }
            if (noSplitRow[c_v] || vsCountOnNode[r_v] != 1) { continue; }
            if (mObj.rp[c_v + 1] - mObj.rp[c_v] != 1 || mObj.ci[mObj.rp[c_v]] != r_v) { continue; }
            if (colCount[c_v] != 1) { continue; }
            bool hasCvInRv = false;
            for (int64_t k = mObj.rp[r_v]; k < mObj.rp[r_v + 1]; ++k) {
                if (mObj.ci[k] == c_v) {
                    hasCvInRv = true;
                    break;
                }
            }
            if (!hasCvInRv || (mObj.rp[r_v + 1] - mObj.rp[r_v]) < 4) { continue; }
            const int64_t railIdx = static_cast<int64_t>(splitRails.size());
            splitRails.push_back({static_cast<int64_t>(vIdx), r_v, c_v, {}});
            rowToRailIdx[r_v] = railIdx;
            rowToRailIdx[c_v] = railIdx;
        }
    }

    std::vector<int64_t> parent(N);
    for (int64_t i = 0; i < N; ++i) { parent[i] = i; }
    auto find_root = [&](int64_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x         = parent[x];
        }
        return x;
    };
    for (int64_t r = 0; r < N; ++r) {
        if (rowToRailIdx[r] >= 0) { continue; }
        const int64_t rowStart = mObj.rp[r];
        const int64_t rowEnd   = mObj.rp[r + 1];
        const int64_t rootR    = find_root(r);
        for (int64_t k = rowStart; k < rowEnd; ++k) {
            const int64_t c = mObj.ci[k];
            if (c >= 0 && c < N && rowToRailIdx[c] < 0) {
                const int64_t rootC = find_root(c);
                if (rootR != rootC) { parent[rootC] = rootR; }
            }
        }
    }
    // Ensure POSNEG current sources stay within a single partition
    for (const auto& cs : mObj.components.currentsources) {
        if (cs.indexInfo.posIndex_ && cs.indexInfo.negIndex_) {
            const int64_t u1 = cs.indexInfo.posIndex_.value();
            const int64_t u2 = cs.indexInfo.negIndex_.value();
            if (rowToRailIdx[u1] < 0 && rowToRailIdx[u2] < 0) {
                const int64_t r1 = find_root(u1);
                const int64_t r2 = find_root(u2);
                if (r1 != r2) { parent[r2] = r1; }
            }
        }
    }

    if (parallel_ && !gpu_ && mcRuns_ <= 1 && !txlines_.empty()) {
        std::vector<int64_t> compSize(static_cast<size_t>(N), 0);
        std::vector<int64_t> compJJs(static_cast<size_t>(N), 0);
        int64_t              numActiveComps = 0;
        for (int64_t r = 0; r < N; ++r) {
            if (rowToRailIdx[r] >= 0) { continue; }
            const int64_t rt = find_root(r);
            if (compSize[rt] == 0) { ++numActiveComps; }
            ++compSize[rt];
        }
        for (const auto& jj : jjs_) {
            const int64_t cRow = jj.indexInfo.currentIndex_.value();
            if (cRow >= 0 && cRow < N && rowToRailIdx[cRow] < 0) { ++compJJs[find_root(cRow)]; }
        }
        std::vector<size_t> txOrder(txlines_.size());
        for (size_t idx = 0; idx < txlines_.size(); ++idx) { txOrder[idx] = idx; }
        std::sort(txOrder.begin(), txOrder.end(), [&](size_t a, size_t b) {
            return txlines_[a].timestepDelay_ < txlines_[b].timestepDelay_;
        });
        int64_t maxInitComp = 0;
        for (int64_t r = 0; r < N; ++r) {
            if (rowToRailIdx[r] < 0 && parent[r] == r) {
                maxInitComp = std::max<int64_t>(maxInitComp, compSize[r]);
            }
        }
        // Pass 1: Absorb passive 0-JJ PTL-via / stub islands across shortest PTLs
        for (size_t txIdx : txOrder) {
            const int64_t u1 = txlines_[txIdx].indexInfo.currentIndex_.value();
            const int64_t u2 = txlines_[txIdx].currentIndex2_;
            const int64_t r1 = find_root(u1);
            const int64_t r2 = find_root(u2);
            if (r1 == r2 || numActiveComps <= 2) { continue; }
            if ((compJJs[r1] == 0 && compSize[r1] <= 16) || (compJJs[r2] == 0 && compSize[r2] <= 16)) {
                parent[r2]    = r1;
                compSize[r1] += compSize[r2];
                compJJs[r1]  += compJJs[r2];
                --numActiveComps;
            }
        }
        // Pass 2: Transactional level-by-level short-PTL coarsening for k < 4 within 2x initial max block size
        const int64_t minTargetParts = 32;
        const int64_t maxAllowedComp = maxInitComp * 2;
        size_t        ordIdx         = 0;
        while (ordIdx < txOrder.size()) {
            const int64_t curK = txlines_[txOrder[ordIdx]].timestepDelay_;
            if (curK >= 4) { break; }
            size_t nextOrd = ordIdx;
            while (nextOrd < txOrder.size() && txlines_[txOrder[nextOrd]].timestepDelay_ == curK) { ++nextOrd; }
            bool hasInterAtK = false;
            for (size_t m = ordIdx; m < nextOrd; ++m) {
                const auto& tx = txlines_[txOrder[m]];
                if (find_root(tx.indexInfo.currentIndex_.value()) != find_root(tx.currentIndex2_)) {
                    hasInterAtK = true;
                    break;
                }
            }
            if (hasInterAtK) {
                auto    savedParent = parent;
                auto    savedSize   = compSize;
                auto    savedJJs    = compJJs;
                int64_t savedActive = numActiveComps;
                bool    levelOk     = true;
                for (size_t m = ordIdx; m < nextOrd; ++m) {
                    const auto&   tx = txlines_[txOrder[m]];
                    const int64_t r1 = find_root(tx.indexInfo.currentIndex_.value());
                    const int64_t r2 = find_root(tx.currentIndex2_);
                    if (r1 == r2) { continue; }
                    if (numActiveComps <= minTargetParts || compSize[r1] + compSize[r2] > maxAllowedComp) {
                        levelOk = false;
                        break;
                    }
                    parent[r2]    = r1;
                    compSize[r1] += compSize[r2];
                    compJJs[r1]  += compJJs[r2];
                    --numActiveComps;
                }
                if (!levelOk) {
                    parent         = std::move(savedParent);
                    compSize       = std::move(savedSize);
                    compJJs        = std::move(savedJJs);
                    numActiveComps = savedActive;
                    break;
                }
            }
            ordIdx = nextOrd;
        }
    }

    std::unordered_map<int64_t, int64_t> rootToPart;
    std::vector<int64_t>                 rowPart(N, -1);
    for (int64_t r = 0; r < N; ++r) {
        if (rowToRailIdx[r] >= 0) { continue; }
        const int64_t root = find_root(r);
        auto          it   = rootToPart.find(root);
        if (it == rootToPart.end()) {
            const int64_t newPart = static_cast<int64_t>(rootToPart.size());
            rootToPart.emplace(root, newPart);
            rowPart[r] = newPart;
        } else {
            rowPart[r] = it->second;
        }
    }

    const int64_t nParts = static_cast<int64_t>(rootToPart.size());
    if (nParts < 1) { return; }

    for (auto& rail : splitRails) {
        for (int64_t k = mObj.rp[rail.nodeRow]; k < mObj.rp[rail.nodeRow + 1]; ++k) {
            const int64_t c = mObj.ci[k];
            if (c >= 0 && c < N && rowToRailIdx[c] < 0 && rowPart[c] >= 0) {
                rail.parts.push_back(rowPart[c]);
            }
        }
        std::sort(rail.parts.begin(), rail.parts.end());
        rail.parts.erase(std::unique(rail.parts.begin(), rail.parts.end()), rail.parts.end());
        if (rail.parts.empty()) { rail.parts.push_back(0); }
    }

    std::vector<int64_t> estPartN(nParts, 0);
    for (int64_t r = 0; r < N; ++r) {
        if (rowToRailIdx[r] < 0) { ++estPartN[rowPart[r]]; }
    }
    for (const auto& rail : splitRails) {
        for (int64_t p : rail.parts) { estPartN[p] += 2; }
    }
    int64_t maxPartN = 0;
    for (int64_t p = 0; p < nParts; ++p) { maxPartN = std::max<int64_t>(maxPartN, estPartN[p]); }

    if (nParts < 2 && mcRuns_ <= 1) { return; }
    if (mcRuns_ <= 1 && maxPartN * 4 > N * 3) { return; }
    if (gpu_ && mcRuns_ <= 1 && (maxPartN > 512 || nParts < 4 || N < 2048)) { return; }

    partitions_.resize(nParts);
    std::vector<int64_t> localRow(N, 0);
    for (int64_t r = 0; r < N; ++r) {
        if (rowToRailIdx[r] >= 0) { continue; }
        const int64_t p  = rowPart[r];
        localRow[r]      = partitions_[p].n++;
        partitions_[p].globalRows.push_back(r);
    }

    const size_t                      nSplitRails = splitRails.size();
    std::vector<std::vector<int64_t>> railPartNodeGlob(nSplitRails, std::vector<int64_t>(nParts, -1));
    std::vector<std::vector<int64_t>> railPartNodeLoc(nSplitRails, std::vector<int64_t>(nParts, -1));
    std::vector<std::vector<int64_t>> railPartCurLoc(nSplitRails, std::vector<int64_t>(nParts, -1));
    std::vector<std::vector<int64_t>> partRailList(nParts);

    int64_t nextVirtualRow = N;
    for (size_t rIdx = 0; rIdx < nSplitRails; ++rIdx) {
        const auto& rail = splitRails[rIdx];
        for (size_t m = 0; m < rail.parts.size(); ++m) {
            const int64_t p           = rail.parts[m];
            const int64_t globNodeRow = (m == 0) ? rail.nodeRow : nextVirtualRow++;
            const int64_t globCurRow  = (m == 0) ? rail.curRow : nextVirtualRow++;
            if (m == 0) {
                rowPart[rail.nodeRow]  = p;
                rowPart[rail.curRow]   = p;
                localRow[rail.nodeRow] = partitions_[p].n;
                localRow[rail.curRow]  = partitions_[p].n + 1;
            }
            const int64_t locNode = partitions_[p].n++;
            partitions_[p].globalRows.push_back(globNodeRow);
            const int64_t locCur = partitions_[p].n++;
            partitions_[p].globalRows.push_back(globCurRow);

            railPartNodeGlob[rIdx][p] = globNodeRow;
            railPartNodeLoc[rIdx][p]  = locNode;
            railPartCurLoc[rIdx][p]   = locCur;
            partRailList[p].push_back(static_cast<int64_t>(rIdx));

            if (m > 0) {
                VoltageSource vsClone = vsources_[rail.vsIdx];
                if (vsClone.indexInfo.nodeConfig_ == NodeConfig::POSGND) {
                    vsClone.indexInfo.posIndex_ = globNodeRow;
                } else {
                    vsClone.indexInfo.negIndex_ = globNodeRow;
                }
                vsClone.indexInfo.currentIndex_ = globCurRow;
                const int64_t cloneVsIdx        = static_cast<int64_t>(vsources_.size());
                vsources_.push_back(vsClone);
                partitions_[p].vsIndices.push_back(cloneVsIdx);
            }
        }
    }
    if (nextVirtualRow > N) {
        b_.assign(static_cast<size_t>(nextVirtualRow), 0.0);
        x_.resize(static_cast<size_t>(nextVirtualRow), 0.0);
    }

    std::vector<int64_t> globalNzToPartNz(mObj.nz.size(), -1);
    for (int64_t p = 0; p < nParts; ++p) {
        auto& part = partitions_[p];
        part.rp.reserve(part.n + 1);
        part.rp.push_back(0);
        part.xLocal.assign(part.n, 0.0);
        const int64_t nNonRail = part.n - 2 * static_cast<int64_t>(partRailList[p].size());
        for (int64_t locR = 0; locR < nNonRail; ++locR) {
            const int64_t globR    = part.globalRows[locR];
            const int64_t rowStart = mObj.rp[globR];
            const int64_t rowEnd   = mObj.rp[globR + 1];
            for (int64_t k = rowStart; k < rowEnd; ++k) {
                globalNzToPartNz[k] = static_cast<int64_t>(part.nz.size());
                const int64_t c     = mObj.ci[k];
                const int64_t rIdx  = (c >= 0 && c < N) ? rowToRailIdx[c] : -1;
                const int64_t locC  = (rIdx >= 0) ? railPartNodeLoc[rIdx][p] : localRow[c];
                part.ci.push_back(locC);
                part.nz.push_back(mObj.nz[k]);
            }
            part.rp.push_back(static_cast<int64_t>(part.nz.size()));
        }
        for (int64_t rIdx : partRailList[p]) {
            const auto&   rail     = splitRails[rIdx];
            const int64_t rowStart = mObj.rp[rail.nodeRow];
            const int64_t rowEnd   = mObj.rp[rail.nodeRow + 1];
            for (int64_t k = rowStart; k < rowEnd; ++k) {
                const int64_t c = mObj.ci[k];
                if (c == rail.curRow) {
                    part.ci.push_back(railPartCurLoc[rIdx][p]);
                    part.nz.push_back(mObj.nz[k]);
                } else if (c >= 0 && c < N && rowToRailIdx[c] < 0 && rowPart[c] == p) {
                    part.ci.push_back(localRow[c]);
                    part.nz.push_back(mObj.nz[k]);
                }
            }
            part.rp.push_back(static_cast<int64_t>(part.nz.size()));

            const int64_t kCur = mObj.rp[rail.curRow];
            part.ci.push_back(railPartNodeLoc[rIdx][p]);
            part.nz.push_back(mObj.nz[kCur]);
            part.rp.push_back(static_cast<int64_t>(part.nz.size()));
        }
    }

    auto remap_node = [&](std::optional<int64_t>& nodeOpt, int64_t p) {
        if (!splitRails.empty() && nodeOpt.has_value()) {
            const int64_t u = nodeOpt.value();
            if (u >= 0 && u < N && rowToRailIdx[u] >= 0) {
                const int64_t gNew = railPartNodeGlob[rowToRailIdx[u]][p];
                if (gNew >= 0) { nodeOpt = gNew; }
            }
        }
    };

    jjPartIdx_.resize(jjs_.size(), 0);
    jjPartNzIdx_.resize(jjs_.size(), 0);
    for (size_t idx = 0; idx < jjs_.size(); ++idx) {
        const int64_t globR = jjs_[idx].indexInfo.currentIndex_.value();
        const int64_t p     = rowPart[globR];
        remap_node(jjs_[idx].indexInfo.posIndex_, p);
        remap_node(jjs_[idx].indexInfo.negIndex_, p);
        jjPartIdx_[idx]     = p;
        jjPartNzIdx_[idx]   = globalNzToPartNz[jjs_[idx].nzBackIndex_];
        partitions_[p].jjIndices.push_back(static_cast<int64_t>(idx));
    }
    auto find_part_nz = [&](int64_t p, int64_t globR, int64_t globC) -> int64_t {
        const auto&   part = partitions_[p];
        const int64_t locR = localRow[globR];
        const int64_t locC = localRow[globC];
        for (int64_t k = part.rp[locR]; k < part.rp[locR + 1]; ++k) {
            if (part.ci[k] == locC) { return k; }
        }
        return -1;
    };

    resPartIdx_.resize(resistors_.size(), 0);
    resPartNzIdx_.resize(resistors_.size(), -1);
    for (size_t idx = 0; idx < resistors_.size(); ++idx) {
        const int64_t globR = resistors_[idx].indexInfo.currentIndex_.value();
        const int64_t p     = rowPart[globR];
        remap_node(resistors_[idx].indexInfo.posIndex_, p);
        remap_node(resistors_[idx].indexInfo.negIndex_, p);
        resPartIdx_[idx]    = p;
        resPartNzIdx_[idx]  = find_part_nz(p, globR, globR);
        partitions_[p].resIndices.push_back(static_cast<int64_t>(idx));
    }

    indPartIdx_.resize(inductors_.size(), 0);
    indPartNzIdx_.resize(inductors_.size(), -1);
    indMutPartNzIdx_.resize(inductors_.size());
    for (size_t idx = 0; idx < inductors_.size(); ++idx) {
        const int64_t globR = inductors_[idx].indexInfo.currentIndex_.value();
        const int64_t p     = rowPart[globR];
        remap_node(inductors_[idx].indexInfo.posIndex_, p);
        remap_node(inductors_[idx].indexInfo.negIndex_, p);
        indPartIdx_[idx]    = p;
        indPartNzIdx_[idx]  = find_part_nz(p, globR, globR);
        const auto& muts    = inductors_[idx].get_mutualInductance();
        indMutPartNzIdx_[idx].resize(muts.size(), -1);
        for (size_t mIdx = 0; mIdx < muts.size(); ++mIdx) {
            const int64_t globC           = inductors_[muts[mIdx].first].indexInfo.currentIndex_.value();
            indMutPartNzIdx_[idx][mIdx]   = find_part_nz(p, globR, globC);
        }
        partitions_[p].indIndices.push_back(static_cast<int64_t>(idx));
    }

    capPartIdx_.resize(capacitors_.size(), 0);
    capPartNzIdx_.resize(capacitors_.size(), -1);
    for (size_t idx = 0; idx < capacitors_.size(); ++idx) {
        const int64_t globR = capacitors_[idx].indexInfo.currentIndex_.value();
        const int64_t p     = rowPart[globR];
        remap_node(capacitors_[idx].indexInfo.posIndex_, p);
        remap_node(capacitors_[idx].indexInfo.negIndex_, p);
        capPartIdx_[idx]    = p;
        capPartNzIdx_[idx]  = find_part_nz(p, globR, globR);
        partitions_[p].capIndices.push_back(static_cast<int64_t>(idx));
    }
    const size_t nOrigVs = mObj.components.vsIndices.size();
    for (size_t idx = 0; idx < nOrigVs; ++idx) {
        partitions_[rowPart[vsources_[idx].indexInfo.currentIndex_.value()]].vsIndices.push_back(
                static_cast<int64_t>(idx));
    }
    for (size_t idx = 0; idx < psources_.size(); ++idx) {
        partitions_[rowPart[psources_[idx].indexInfo.currentIndex_.value()]].psIndices.push_back(
                static_cast<int64_t>(idx));
    }
    for (size_t idx = 0; idx < mObj.components.currentsources.size(); ++idx) {
        const auto& cs = mObj.components.currentsources[idx];
        int64_t     p  = 0;
        if (cs.indexInfo.posIndex_) {
            p = rowPart[cs.indexInfo.posIndex_.value()];
        } else if (cs.indexInfo.negIndex_) {
            p = rowPart[cs.indexInfo.negIndex_.value()];
        }
        partitions_[p].csIndices.push_back(static_cast<int64_t>(idx));
    }
    for (size_t idx = 0; idx < ccvss_.size(); ++idx) {
        partitions_[rowPart[ccvss_[idx].indexInfo.currentIndex_.value()]].ccvsIndices.push_back(
                static_cast<int64_t>(idx));
    }
    for (size_t idx = 0; idx < vccss_.size(); ++idx) {
        partitions_[rowPart[vccss_[idx].indexInfo.currentIndex_.value()]].vccsIndices.push_back(
                static_cast<int64_t>(idx));
    }
    int64_t kMin = txlines_.empty() ? 8192 : 1024;
    for (size_t idx = 0; idx < txlines_.size(); ++idx) {
        auto&         tx = txlines_[idx];
        const int64_t p1 = rowPart[tx.indexInfo.currentIndex_.value()];
        const int64_t p2 = rowPart[tx.currentIndex2_];
        remap_node(tx.indexInfo.posIndex_, p1);
        remap_node(tx.indexInfo.negIndex_, p1);
        remap_node(tx.posIndex2_, p2);
        remap_node(tx.negIndex2_, p2);
        if (p1 != p2 || gpu_ || mcRuns_ > 1) {
            kMin = std::min<int64_t>(kMin, tx.timestepDelay_);
        }
        partitions_[p1].txPort1Indices.push_back(static_cast<int64_t>(idx));
        partitions_[p2].txPort2Indices.push_back(static_cast<int64_t>(idx));
    }
    windowSize_ = (kMin >= 1) ? std::min<int64_t>(kMin, std::max<int64_t>(1, simSize_)) : 0;
    if (windowSize_ >= 1) {
        for (auto& tx : txlines_) {
            const int64_t reqHist = std::max<int64_t>(tx.histSize_, tx.timestepDelay_ + windowSize_ + 4);
            if (reqHist > tx.histSize_) {
                std::vector<TransmissionLine::TxHistEntry> newHist(
                        static_cast<size_t>(reqHist), TransmissionLine::TxHistEntry{});
                if (tx.loadedSteps_ > 0 && !tx.hist_.empty()) {
                    const int64_t startStep = std::max<int64_t>(0, tx.loadedSteps_ - tx.histSize_);
                    for (int64_t st = startStep; st < tx.loadedSteps_; ++st) {
                        newHist[st % reqHist] = tx.hist_[st % tx.histSize_];
                    }
                }
                tx.hist_     = std::move(newHist);
                tx.histSize_ = reqHist;
            }
        }
    }

    if (!mObj.relevantTraces.empty()) {
        for (const auto& globR : mObj.relevantIndices) {
            if (globR >= 0 && globR < N) {
                partitions_[rowPart[globR]].traceGlobalRows.push_back(globR);
            }
        }
    } else {
        for (int64_t globR = 0; globR < static_cast<int64_t>(results.xVector.size()) && globR < N; ++globR) {
            if (results.xVector[globR].has_value()) {
                partitions_[rowPart[globR]].traceGlobalRows.push_back(globR);
            }
        }
    }

    usePartitions_ = true;
    if (verb_ >= 1) {
        std::cout << "JoSIM: Partitioned MNA matrix (" << N << " equations) into " << nParts
                  << " independent KLU blocks (max block = " << maxPartN
                  << " eqns, PTL lookahead window W = " << windowSize_ << " steps)\n";
    }
#else
    (void) mObj;
#endif
}

bool Simulation::setup_gpu_solver(Matrix& mObj) {
#if defined(JOSIM_CUDA) && !defined(SLU)
    if (!usePartitions_ || windowSize_ < 1 || hasJJThermalNoise_ || hasResistorThermalNoise_
        || correctorIter_ > 0 || saveStateFile_.has_value()) {
        return false;
    }

    const int64_t nParts = static_cast<int64_t>(partitions_.size());
    if (nParts < 4) { return false; }
    for (int64_t p = 0; p < nParts; ++p) {
        if (partitions_[p].n > 512) { return false; }
    }
    const int64_t N              = static_cast<int64_t>(mObj.rp.size()) - 1;
    const int64_t totalStateRows = std::max<int64_t>(N, static_cast<int64_t>(x_.size()));

    std::vector<int32_t> globalToAbsLocal(totalStateRows, 0);
    int32_t              rowOffset = 0;
    for (int64_t p = 0; p < nParts; ++p) {
        const auto& part = partitions_[p];
        for (int64_t locR = 0; locR < part.n; ++locR) {
            globalToAbsLocal[part.globalRows[locR]] = rowOffset + static_cast<int32_t>(locR);
        }
        rowOffset += static_cast<int32_t>(part.n);
    }

    std::vector<GpuPartDesc>    gpuParts(nParts);
    std::vector<int32_t>        P;
    std::vector<int32_t>        Q;
    std::vector<int32_t>        luRp;
    std::vector<int32_t>        luDiag;
    std::vector<int32_t>        luCi;
    std::vector<int32_t>        luSrcNz;
    std::vector<double>         luVal;
    std::vector<double>         partNz;
    std::vector<double>         xInit(rowOffset, 0.0);
    for (int64_t r = 0; r < totalStateRows; ++r) { xInit[globalToAbsLocal[r]] = x_[r]; }

    P.reserve(rowOffset);
    Q.reserve(rowOffset);
    luDiag.reserve(rowOffset);
    luRp.reserve(rowOffset + nParts);

    std::vector<GpuJJ>          gpuJJs;
    std::vector<GpuRes>         gpuRess;
    std::vector<GpuInd>         gpuInds;
    std::vector<GpuMut>         gpuMuts;
    std::vector<GpuCap>         gpuCaps;
    std::vector<GpuVS>          gpuVSs;
    std::vector<GpuPS>          gpuPSs;
    std::vector<GpuCS>          gpuCSs;
    std::vector<GpuCCVS>        gpuCCVSs;
    std::vector<GpuVCCS>        gpuVCCSs;
    std::vector<GpuTxHalf>      gpuTxHalves;
    std::vector<GpuRelTrace>    gpuRelTraces;

    gpuJJs.reserve(jjs_.size());
    gpuRess.reserve(resistors_.size());
    gpuInds.reserve(inductors_.size());
    gpuCaps.reserve(capacitors_.size());
    gpuVSs.reserve(vsources_.size());
    gpuPSs.reserve(psources_.size());
    gpuCSs.reserve(mObj.components.currentsources.size());
    gpuCCVSs.reserve(ccvss_.size());
    gpuVCCSs.reserve(vccss_.size());
    gpuTxHalves.reserve(txlines_.size() * 2);

    std::vector<int32_t> globalIndToGpuInd(inductors_.size(), -1);
    {
        int32_t gIndCounter = 0;
        for (int64_t p = 0; p < nParts; ++p) {
            for (int64_t idx : partitions_[p].indIndices) {
                globalIndToGpuInd[idx] = gIndCounter++;
            }
        }
    }

    int32_t curRowOff = 0;
    for (int64_t p = 0; p < nParts; ++p) {
        const auto& part = partitions_[p];
        if (!part.symbolic || !part.numeric || !part.symbolic->Q || !part.numeric->Pnum) {
            return false;
        }
        const int32_t n      = static_cast<int32_t>(part.n);
        GpuPartDesc&  desc   = gpuParts[p];
        desc.n               = n;
        desc.rowStart        = curRowOff;
        desc.rpStart         = static_cast<int32_t>(luRp.size());
        desc.luStart         = static_cast<int32_t>(luCi.size());
        desc.nzStart         = static_cast<int32_t>(partNz.size());
        desc.nzCount         = static_cast<int32_t>(part.nz.size());

        partNz.insert(partNz.end(), part.nz.begin(), part.nz.end());

        std::vector<int32_t> invQ(n, 0);
        for (int32_t j = 0; j < n; ++j) {
            const int32_t pRow = static_cast<int32_t>(part.symbolic->Q[j]);
            const int32_t qCol = static_cast<int32_t>(part.numeric->Pnum[j]);
            P.push_back(pRow);
            Q.push_back(qCol);
            invQ[qCol] = j;
        }

        // Build static CSR (L_p + U_p) pattern and initial numeric values for P_p * A_p * Q_p
        for (int32_t r = 0; r < n; ++r) {
            luRp.push_back(static_cast<int32_t>(luCi.size()) - desc.luStart);
            const int32_t origR  = P[curRowOff + r];
            const int64_t kStart = part.rp[origR];
            const int64_t kEnd   = part.rp[origR + 1];

            // Collect original nonzeros in permuted column order
            std::vector<std::pair<int32_t, int32_t>> origCols;
            origCols.reserve(static_cast<size_t>(kEnd - kStart + 4));
            for (int64_t k = kStart; k < kEnd; ++k) {
                origCols.emplace_back(invQ[part.ci[k]], desc.nzStart + static_cast<int32_t>(k));
            }
            std::sort(origCols.begin(), origCols.end());
            // Deduplicate if any parallel static elements stamped the same (row, col)
            if (origCols.size() > 1) {
                size_t writePos = 0;
                for (size_t readPos = 1; readPos < origCols.size(); ++readPos) {
                    if (origCols[readPos].first == origCols[writePos].first) {
                        partNz[origCols[writePos].second] += partNz[origCols[readPos].second];
                    } else {
                        origCols[++writePos] = origCols[readPos];
                    }
                }
                origCols.resize(writePos + 1);
            }

            // Symbolic fill-in closure across k < r
            std::vector<std::pair<int32_t, int32_t>> rowEntries = origCols;
            // Ensure diagonal entry r exists symbolically
            {
                auto itDiag = std::lower_bound(
                        rowEntries.begin(), rowEntries.end(), std::make_pair(r, -1));
                if (itDiag == rowEntries.end() || itDiag->first != r) {
                    rowEntries.insert(itDiag, std::make_pair(r, -1));
                }
            }
            for (size_t idx = 0; idx < rowEntries.size(); ++idx) {
                const int32_t colK = rowEntries[idx].first;
                if (colK >= r) { break; }
                const int32_t kDiag = luDiag[curRowOff + colK];
                const int32_t kEnd  = luRp[desc.rpStart + colK + 1];
                for (int32_t idxU = kDiag + 1; idxU < kEnd; ++idxU) {
                    const int32_t colU = luCi[desc.luStart + idxU];
                    auto          it   = std::lower_bound(
                            rowEntries.begin(), rowEntries.end(), std::make_pair(colU, -1));
                    if (it == rowEntries.end() || it->first != colU) {
                        const size_t curIdx = idx;
                        rowEntries.insert(it, std::make_pair(colU, -1));
                        idx = curIdx;
                    }
                }
            }

            const int32_t rStart = static_cast<int32_t>(luCi.size()) - desc.luStart;
            int32_t       rDiag  = -1;
            for (const auto& kv : rowEntries) {
                const int32_t localIdx = static_cast<int32_t>(luCi.size()) - desc.luStart;
                if (kv.first == r) { rDiag = localIdx; }
                luCi.push_back(kv.first);
                luSrcNz.push_back(kv.second);
                luVal.push_back((kv.second >= 0) ? partNz[kv.second] : 0.0);
            }
            if (rDiag < 0) { return false; }
            luDiag.push_back(rDiag);
            const int32_t rEnd = static_cast<int32_t>(luCi.size()) - desc.luStart;

            // Numeric sparse IKJ elimination for row r
            for (int32_t idxL = rStart; idxL < rDiag; ++idxL) {
                const int32_t colK  = luCi[desc.luStart + idxL];
                const int32_t kDiag = luDiag[curRowOff + colK];
                const int32_t kEndU = luRp[desc.rpStart + colK + 1];
                const double  piv   = luVal[desc.luStart + kDiag];
                if (piv == 0.0) { return false; }
                const double mult           = luVal[desc.luStart + idxL] / piv;
                luVal[desc.luStart + idxL]  = mult;
                int32_t pI                  = idxL + 1;
                for (int32_t idxU = kDiag + 1; idxU < kEndU; ++idxU) {
                    const int32_t colU = luCi[desc.luStart + idxU];
                    while (luCi[desc.luStart + pI] < colU) { ++pI; }
                    luVal[desc.luStart + pI] -= mult * luVal[desc.luStart + idxU];
                }
            }
            if (luVal[desc.luStart + rDiag] == 0.0) { return false; }
        }
        luRp.push_back(static_cast<int32_t>(luCi.size()) - desc.luStart);
        desc.luNnz = static_cast<int32_t>(luCi.size()) - desc.luStart;

        // Populate device structs for partition p
        desc.jjStart = static_cast<int32_t>(gpuJJs.size());
        desc.jjCount = static_cast<int32_t>(part.jjIndices.size());
        for (int64_t jIdx : part.jjIndices) {
            const auto& jj   = jjs_[jIdx];
            const auto& m    = jj.model_;
            GpuJJ       gjj{};
            gjj.posIdx       = jj.indexInfo.posIndex_ ? globalToAbsLocal[jj.indexInfo.posIndex_.value()] : -1;
            gjj.negIdx       = jj.indexInfo.negIndex_ ? globalToAbsLocal[jj.indexInfo.negIndex_.value()] : -1;
            gjj.curIdx       = globalToAbsLocal[jj.indexInfo.currentIndex_.value()];
            gjj.varIdx       = globalToAbsLocal[jj.variableIndex_];
            gjj.nzIdx        = desc.nzStart + static_cast<int32_t>(jjPartNzIdx_[jIdx]);
            gjj.rtype        = m.rtype();
            gjj.tDep         = m.tDep() ? 1 : 0;
            const auto& cpr  = m.cpr();
            gjj.cprLen       = std::min<int32_t>(8, static_cast<int32_t>(cpr.size()));
            for (int32_t h = 0; h < gjj.cprLen; ++h) { gjj.cpr[h] = cpr[h]; }
            gjj.ic           = m.ic();
            gjj.c            = m.c();
            gjj.r0           = m.r0();
            gjj.rn           = m.rn();
            gjj.phiOff       = m.phiOff();
            gjj.t            = m.t();
            gjj.d            = m.d();
            gjj.del          = jj.del_;
            gjj.lowerB       = jj.lowerB_;
            gjj.upperB       = jj.upperB_;
            gjj.gLarge       = jj.gLarge_;
            gjj.negInvSubgap = jj.negInvSubgap_;
            gjj.negInvTrans  = jj.negInvTrans_;
            gjj.negInvNormal = jj.negInvNormal_;
            gjj.pn1          = jj.pn1_;
            gjj.pn2          = jj.pn2_;
            gjj.pn3          = jj.pn3_;
            gjj.pn4          = jj.pn4_;
            gjj.phi0         = jj.phi0_;
            gjj.vn1          = jj.vn1_;
            gjj.vn2          = jj.vn2_;
            gjj.vn3          = jj.vn3_;
            gjj.vn4          = jj.vn4_;
            gjj.vn5          = jj.vn5_;
            gjj.vn6          = jj.vn6_;
            gjj.it           = jj.it_;
            gjj.curNzVal     = jj.matrixInfo.nonZeros_.back();
            gpuJJs.push_back(gjj);
        }

        desc.resStart = static_cast<int32_t>(gpuRess.size());
        desc.resCount = static_cast<int32_t>(part.resIndices.size());
        for (int64_t rIdx : part.resIndices) {
            const auto& res  = resistors_[rIdx];
            GpuRes      gres{};
            gres.posIdx      = res.indexInfo.posIndex_ ? globalToAbsLocal[res.indexInfo.posIndex_.value()] : -1;
            gres.negIdx      = res.indexInfo.negIndex_ ? globalToAbsLocal[res.indexInfo.negIndex_.value()] : -1;
            gres.curIdx      = globalToAbsLocal[res.indexInfo.currentIndex_.value()];
            gres.pn1         = res.pn1_;
            gres.pn2         = res.pn2_;
            gpuRess.push_back(gres);
        }

        desc.indStart = static_cast<int32_t>(gpuInds.size());
        desc.indCount = static_cast<int32_t>(part.indIndices.size());
        for (int64_t lIdx : part.indIndices) {
            const auto& ind  = inductors_[lIdx];
            GpuInd      gind{};
            gind.curIdx      = globalToAbsLocal[ind.indexInfo.currentIndex_.value()];
            gind.L           = ind.netlistInfo.value_;
            gind.In2         = ind.In2_;
            gind.In3         = ind.In3_;
            gind.In4         = ind.In4_;
            gind.mutStart    = static_cast<int32_t>(gpuMuts.size());
            gind.mutCount    = static_cast<int32_t>(ind.get_mutualInductance().size());
            for (const auto& m : ind.get_mutualInductance()) {
                GpuMut gmut{};
                gmut.targetIndIdx = globalIndToGpuInd[m.first];
                gmut.targetCurIdx = globalToAbsLocal[inductors_[m.first].indexInfo.currentIndex_.value()];
                gmut.M            = m.second;
                gpuMuts.push_back(gmut);
            }
            gpuInds.push_back(gind);
        }

        desc.capStart = static_cast<int32_t>(gpuCaps.size());
        desc.capCount = static_cast<int32_t>(part.capIndices.size());
        for (int64_t cIdx : part.capIndices) {
            const auto& cap  = capacitors_[cIdx];
            GpuCap      gcap{};
            gcap.posIdx      = cap.indexInfo.posIndex_ ? globalToAbsLocal[cap.indexInfo.posIndex_.value()] : -1;
            gcap.negIdx      = cap.indexInfo.negIndex_ ? globalToAbsLocal[cap.indexInfo.negIndex_.value()] : -1;
            gcap.curIdx      = globalToAbsLocal[cap.indexInfo.currentIndex_.value()];
            gcap.pn1         = cap.pn1_;
            gcap.pn2         = cap.pn2_;
            gcap.pn3         = cap.pn3_;
            gcap.pn4         = cap.pn4_;
            gpuCaps.push_back(gcap);
        }

        desc.vsStart = static_cast<int32_t>(gpuVSs.size());
        desc.vsCount = static_cast<int32_t>(part.vsIndices.size());
        for (int64_t vIdx : part.vsIndices) {
            const auto& vs  = vsources_[vIdx];
            GpuVS       gvs{};
            gvs.posIdx      = vs.indexInfo.posIndex_ ? globalToAbsLocal[vs.indexInfo.posIndex_.value()] : -1;
            gvs.negIdx      = vs.indexInfo.negIndex_ ? globalToAbsLocal[vs.indexInfo.negIndex_.value()] : -1;
            gvs.curIdx      = globalToAbsLocal[vs.indexInfo.currentIndex_.value()];
            gvs.srcIdx      = static_cast<int32_t>(vs.sourceIndex_);
            gvs.pn1         = vs.pn1_;
            gvs.pn2         = vs.pn2_;
            gpuVSs.push_back(gvs);
        }

        desc.psStart = static_cast<int32_t>(gpuPSs.size());
        desc.psCount = static_cast<int32_t>(part.psIndices.size());
        for (int64_t pIdx : part.psIndices) {
            const auto& ps  = psources_[pIdx];
            GpuPS       gps{};
            gps.curIdx      = globalToAbsLocal[ps.indexInfo.currentIndex_.value()];
            gps.srcIdx      = static_cast<int32_t>(ps.sourceIndex_);
            gpuPSs.push_back(gps);
        }

        desc.csStart = static_cast<int32_t>(gpuCSs.size());
        desc.csCount = static_cast<int32_t>(part.csIndices.size());
        for (int64_t cIdx : part.csIndices) {
            const auto& cs  = mObj.components.currentsources[cIdx];
            GpuCS       gcs{};
            gcs.posIdx      = cs.indexInfo.posIndex_ ? globalToAbsLocal[cs.indexInfo.posIndex_.value()] : -1;
            gcs.negIdx      = cs.indexInfo.negIndex_ ? globalToAbsLocal[cs.indexInfo.negIndex_.value()] : -1;
            gcs.srcIdx      = static_cast<int32_t>(cs.sourceIndex_);
            gpuCSs.push_back(gcs);
        }

        desc.ccvsStart = static_cast<int32_t>(gpuCCVSs.size());
        desc.ccvsCount = static_cast<int32_t>(part.ccvsIndices.size());
        for (int64_t idx : part.ccvsIndices) {
            const auto& ccvs  = ccvss_[idx];
            GpuCCVS     gccvs{};
            gccvs.posIdx      = ccvs.indexInfo.posIndex_ ? globalToAbsLocal[ccvs.indexInfo.posIndex_.value()] : -1;
            gccvs.negIdx      = ccvs.indexInfo.negIndex_ ? globalToAbsLocal[ccvs.indexInfo.negIndex_.value()] : -1;
            gccvs.curIdx      = globalToAbsLocal[ccvs.indexInfo.currentIndex_.value()];
            gpuCCVSs.push_back(gccvs);
        }

        desc.vccsStart = static_cast<int32_t>(gpuVCCSs.size());
        desc.vccsCount = static_cast<int32_t>(part.vccsIndices.size());
        for (int64_t idx : part.vccsIndices) {
            const auto& vccs  = vccss_[idx];
            GpuVCCS     gvccs{};
            gvccs.posIdx2     = vccs.posIndex2_ ? globalToAbsLocal[vccs.posIndex2_.value()] : -1;
            gvccs.negIdx2     = vccs.negIndex2_ ? globalToAbsLocal[vccs.negIndex2_.value()] : -1;
            gvccs.curIdx      = globalToAbsLocal[vccs.indexInfo.currentIndex_.value()];
            gpuVCCSs.push_back(gvccs);
        }

        desc.txHalfStart = static_cast<int32_t>(gpuTxHalves.size());
        for (int64_t tIdx : part.txPort1Indices) {
            const auto& tx   = txlines_[tIdx];
            GpuTxHalf   gtxh{};
            gtxh.txIdx       = static_cast<int32_t>(tIdx);
            gtxh.isPort2     = 0;
            gtxh.posIdx      = tx.indexInfo.posIndex_ ? globalToAbsLocal[tx.indexInfo.posIndex_.value()] : -1;
            gtxh.negIdx      = tx.indexInfo.negIndex_ ? globalToAbsLocal[tx.indexInfo.negIndex_.value()] : -1;
            gtxh.curIdx      = globalToAbsLocal[tx.indexInfo.currentIndex_.value()];
            gtxh.n1          = tx.n1_1_;
            gtxh.n2          = tx.n2_1_;
            gpuTxHalves.push_back(gtxh);
        }
        for (int64_t tIdx : part.txPort2Indices) {
            const auto& tx   = txlines_[tIdx];
            GpuTxHalf   gtxh{};
            gtxh.txIdx       = static_cast<int32_t>(tIdx);
            gtxh.isPort2     = 1;
            gtxh.posIdx      = tx.posIndex2_ ? globalToAbsLocal[tx.posIndex2_.value()] : -1;
            gtxh.negIdx      = tx.negIndex2_ ? globalToAbsLocal[tx.negIndex2_.value()] : -1;
            gtxh.curIdx      = globalToAbsLocal[tx.currentIndex2_];
            gtxh.n1          = tx.n1_2_;
            gtxh.n2          = tx.n2_2_;
            gpuTxHalves.push_back(gtxh);
        }
        desc.txHalfCount = static_cast<int32_t>(gpuTxHalves.size()) - desc.txHalfStart;

        desc.relStart = static_cast<int32_t>(gpuRelTraces.size());
        desc.relCount = static_cast<int32_t>(part.traceGlobalRows.size());
        for (int64_t globR : part.traceGlobalRows) {
            GpuRelTrace grt{};
            grt.localAbsIdx = globalToAbsLocal[globR];
            grt.traceSlot   = static_cast<int32_t>(gpuRelTraces.size());
            gpuRelTraces.push_back(grt);
        }

        curRowOff += n;
    }

    std::vector<GpuTxLine>      gpuTxLines(txlines_.size());
    std::vector<GpuTxHistEntry> gpuTxHist;
    int32_t                     histOff = 0;
    for (size_t idx = 0; idx < txlines_.size(); ++idx) {
        const auto& tx       = txlines_[idx];
        GpuTxLine&  gtx      = gpuTxLines[idx];
        gtx.z0               = tx.netlistInfo.value_;
        gtx.atten            = tx.atten_;
        gtx.k                = tx.timestepDelay_;
        gtx.fracDelay        = tx.fracDelay_;
        gtx.loadedSteps      = tx.loadedSteps_;
        gtx.histOffset       = histOff;
        gtx.histSize         = static_cast<int32_t>(tx.histSize_);
        histOff             += gtx.histSize;
        for (const auto& h : tx.hist_) {
            gpuTxHist.push_back({h.v1, h.v2, h.i1, h.i2});
        }
    }

    cudaSolver_ = std::make_unique<CudaPartitionSolver>();
    const bool ok = cudaSolver_->initialize(static_cast<int32_t>(nParts),
                                            curRowOff,
                                            static_cast<int32_t>(mObj.sourcegen.size()),
                                            static_cast<int32_t>(windowSize_),
                                            static_cast<int32_t>(gpuRelTraces.size()),
                                            static_cast<int32_t>(numKeptSteps_),
                                            simSize_,
                                            stepSize_,
                                            (atyp_ == AnalysisType::Voltage) ? 0 : 1,
                                            gpuParts,
                                            P,
                                            Q,
                                            luRp,
                                            luDiag,
                                            luCi,
                                            luSrcNz,
                                            luVal,
                                            partNz,
                                            xInit,
                                            gpuJJs,
                                            gpuRess,
                                            gpuInds,
                                            gpuMuts,
                                            gpuCaps,
                                            gpuVSs,
                                            gpuPSs,
                                            gpuCSs,
                                            gpuCCVSs,
                                            gpuVCCSs,
                                            gpuTxHalves,
                                            gpuTxLines,
                                            gpuTxHist,
                                            gpuRelTraces,
                                            keptSlot_);
    if (!ok) {
        cudaSolver_.reset();
        return false;
    }
    if (verb_ >= 1) {
        std::cout << "JoSIM: Initialized CUDA GPU PTL Block-Parallel Solver (" << nParts << " partitions, "
                  << luCi.size() << " LU nonzeros, window W = " << windowSize_ << ")\n";
    }
    return true;
#else
    (void) mObj;
    return false;
#endif
}

bool Simulation::setup_gpu_monolithic(Matrix& mObj) {
#if defined(JOSIM_CUDA) && !defined(SLU)
    if (usePartitions_ || hasJJThermalNoise_ || hasResistorThermalNoise_ || correctorIter_ > 0
        || saveStateFile_.has_value()) {
        return false;
    }
    const int64_t N = static_cast<int64_t>(mObj.rp.size()) - 1;
    if (N < 32) { return false; }

    std::vector<GpuJJ>  gpuJJs(jjs_.size());
    std::vector<GpuRes> gpuRess(resistors_.size());
    std::vector<GpuInd> gpuInds(inductors_.size());
    std::vector<GpuMut> gpuMuts;
    std::vector<GpuCap> gpuCaps(capacitors_.size());

    for (size_t idx = 0; idx < jjs_.size(); ++idx) {
        const auto& jj   = jjs_[idx];
        const auto& m    = jj.model_;
        GpuJJ&      gjj  = gpuJJs[idx];
        gjj.posIdx       = jj.indexInfo.posIndex_ ? static_cast<int32_t>(jj.indexInfo.posIndex_.value()) : -1;
        gjj.negIdx       = jj.indexInfo.negIndex_ ? static_cast<int32_t>(jj.indexInfo.negIndex_.value()) : -1;
        gjj.curIdx       = static_cast<int32_t>(jj.indexInfo.currentIndex_.value());
        gjj.varIdx       = static_cast<int32_t>(jj.variableIndex_);
        gjj.nzIdx        = static_cast<int32_t>(jj.nzBackIndex_);
        gjj.rtype        = m.rtype();
        gjj.tDep         = m.tDep() ? 1 : 0;
        const auto& cpr  = m.cpr();
        gjj.cprLen       = std::min<int32_t>(8, static_cast<int32_t>(cpr.size()));
        for (int32_t h = 0; h < gjj.cprLen; ++h) { gjj.cpr[h] = cpr[h]; }
        gjj.ic           = m.ic();
        gjj.c            = m.c();
        gjj.r0           = m.r0();
        gjj.rn           = m.rn();
        gjj.phiOff       = m.phiOff();
        gjj.t            = m.t();
        gjj.d            = m.d();
        gjj.del          = jj.del_;
        gjj.lowerB       = jj.lowerB_;
        gjj.upperB       = jj.upperB_;
        gjj.gLarge       = jj.gLarge_;
        gjj.negInvSubgap = jj.negInvSubgap_;
        gjj.negInvTrans  = jj.negInvTrans_;
        gjj.negInvNormal = jj.negInvNormal_;
        gjj.pn1          = jj.pn1_;
        gjj.pn2          = jj.pn2_;
        gjj.pn3          = jj.pn3_;
        gjj.pn4          = jj.pn4_;
        gjj.phi0         = jj.phi0_;
        gjj.vn1          = jj.vn1_;
        gjj.vn2          = jj.vn2_;
        gjj.vn3          = jj.vn3_;
        gjj.vn4          = jj.vn4_;
        gjj.vn5          = jj.vn5_;
        gjj.vn6          = jj.vn6_;
        gjj.it           = jj.it_;
        gjj.curNzVal     = jj.matrixInfo.nonZeros_.back();
        gjj.cTerm        = jj.cTerm_;
    }

    for (size_t idx = 0; idx < resistors_.size(); ++idx) {
        const auto& res  = resistors_[idx];
        GpuRes&     gres = gpuRess[idx];
        gres.posIdx      = res.indexInfo.posIndex_ ? static_cast<int32_t>(res.indexInfo.posIndex_.value()) : -1;
        gres.negIdx      = res.indexInfo.negIndex_ ? static_cast<int32_t>(res.indexInfo.negIndex_.value()) : -1;
        gres.curIdx      = static_cast<int32_t>(res.indexInfo.currentIndex_.value());
        gres.pn1         = res.pn1_;
        gres.pn2         = res.pn2_;
    }

    for (size_t idx = 0; idx < inductors_.size(); ++idx) {
        const auto& ind  = inductors_[idx];
        GpuInd&     gind = gpuInds[idx];
        gind.curIdx      = static_cast<int32_t>(ind.indexInfo.currentIndex_.value());
        gind.mutStart    = static_cast<int32_t>(gpuMuts.size());
        gind.L           = ind.netlistInfo.value_;
        gind.In2         = ind.In2_;
        gind.In3         = ind.In3_;
        gind.In4         = ind.In4_;
        for (const auto& m : ind.get_mutualInductance()) {
            GpuMut gmut{};
            gmut.targetIndIdx = static_cast<int32_t>(m.first);
            gmut.targetCurIdx = static_cast<int32_t>(inductors_[m.first].indexInfo.currentIndex_.value());
            gmut.M            = m.second;
            gpuMuts.push_back(gmut);
        }
        gind.mutCount = static_cast<int32_t>(gpuMuts.size()) - gind.mutStart;
    }

    for (size_t idx = 0; idx < capacitors_.size(); ++idx) {
        const auto& cap  = capacitors_[idx];
        GpuCap&     gcap = gpuCaps[idx];
        gcap.posIdx      = cap.indexInfo.posIndex_ ? static_cast<int32_t>(cap.indexInfo.posIndex_.value()) : -1;
        gcap.negIdx      = cap.indexInfo.negIndex_ ? static_cast<int32_t>(cap.indexInfo.negIndex_.value()) : -1;
        gcap.curIdx      = static_cast<int32_t>(cap.indexInfo.currentIndex_.value());
        gcap.pn1         = cap.pn1_;
        gcap.pn2         = cap.pn2_;
        gcap.pn3         = cap.pn3_;
        gcap.pn4         = cap.pn4_;
    }

    std::vector<double> xInit(x_.begin(), x_.begin() + N);
    cudaSolver_   = std::make_unique<CudaPartitionSolver>();
    const bool ok = cudaSolver_->initialize_monolithic(static_cast<int32_t>(N),
                                                       simSize_,
                                                       stepSize_,
                                                       (atyp_ == AnalysisType::Voltage) ? 0 : 1,
                                                       xInit,
                                                       gpuJJs,
                                                       gpuRess,
                                                       gpuInds,
                                                       gpuMuts,
                                                       gpuCaps);
    if (!ok) {
        cudaSolver_.reset();
        return false;
    }
    if (verb_ >= 1) {
        std::cout << "JoSIM: Initialized CUDA GPU Monolithic Device Solver (" << jjs_.size() << " JJs, "
                  << inductors_.size() << " inductors, " << gpuMuts.size() << " mutual terms)\n";
    }
    return true;
#else
    (void) mObj;
    return false;
#endif
}

bool Simulation::setup_gpu_monolithic_full(Matrix& mObj) {
#if defined(JOSIM_CUDA) && !defined(SLU)
    if (usePartitions_ || hasJJThermalNoise_ || hasResistorThermalNoise_ || correctorIter_ > 0
        || saveStateFile_.has_value()) {
        return false;
    }
    const int64_t N = static_cast<int64_t>(mObj.rp.size()) - 1;
    if (N < 4 || !Symbolic_ || !Numeric_ || !Symbolic_->Q || !Numeric_->Pnum || Common_.btf != 0 || Common_.scale != 0
        || Numeric_->Offp[N] != 0) {
        return false;
    }

    const int64_t lnz = Numeric_->lnz;
    const int64_t unz = Numeric_->unz;
    if (lnz <= 0 || unz <= 0) { return false; }

    std::vector<int64_t> Lp64(N + 1), Li64(lnz), Up64(N + 1), Ui64(unz);
    std::vector<int64_t> Fp64(N + 1), Fi64(1), Pnum64(N), Q64(N), R64(N + 1);
    std::vector<double>  Lx(lnz), Ux(unz), Fx(1), Rs(N);
    if (!klu_l_extract(Numeric_,
                       Symbolic_,
                       Lp64.data(),
                       Li64.data(),
                       Lx.data(),
                       Up64.data(),
                       Ui64.data(),
                       Ux.data(),
                       Fp64.data(),
                       Fi64.data(),
                       Fx.data(),
                       Pnum64.data(),
                       Q64.data(),
                       Rs.data(),
                       R64.data(),
                       &Common_)) {
        return false;
    }

    // Permutations for CSR matrix A: (P * A * Q) = L_csr * U_csr
    // where P[r] = Symbolic_->Q[r] and Q[c] = Numeric_->Pnum[c]
    std::vector<int32_t> P(N), Q(N);
    for (int64_t i = 0; i < N; ++i) {
        P[i] = static_cast<int32_t>(Q64[i]);
        Q[i] = static_cast<int32_t>(Pnum64[i]);
    }

    // Build sorted CSR factors L_csr (unit diagonal) and U_csr (non-unit diagonal)
    // From KLU: (P_klu * A^T * Q_klu)^T = U_klu^T * L_klu^T = (U_klu^T * D^{-1}) * (D * L_klu^T)
    std::vector<double>  diagD(N, 1.0);
    std::vector<int32_t> csrRowPtrL(N + 1, 0), csrColIndL(unz, 0);
    std::vector<double>  csrValL(unz, 0.0);
    std::vector<std::pair<int32_t, double>> rowBuf;
    for (int64_t r = 0; r < N; ++r) {
        const int64_t kStart = Up64[r];
        const int64_t kEnd   = Up64[r + 1];
        csrRowPtrL[r]        = static_cast<int32_t>(kStart);
        rowBuf.clear();
        for (int64_t k = kStart; k < kEnd; ++k) {
            rowBuf.emplace_back(static_cast<int32_t>(Ui64[k]), Ux[k]);
        }
        std::sort(rowBuf.begin(), rowBuf.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        if (rowBuf.empty() || rowBuf.back().first != static_cast<int32_t>(r) || rowBuf.back().second == 0.0) {
            return false;
        }
        diagD[r] = rowBuf.back().second;
        for (size_t idx = 0; idx < rowBuf.size(); ++idx) {
            const int32_t col        = rowBuf[idx].first;
            csrColIndL[kStart + idx] = col;
            csrValL[kStart + idx]    = (col == static_cast<int32_t>(r)) ? 1.0 : (rowBuf[idx].second / diagD[col]);
        }
    }
    csrRowPtrL[N] = static_cast<int32_t>(unz);

    std::vector<int32_t> csrRowPtrU(N + 1, 0), csrColIndU(lnz, 0);
    std::vector<double>  csrValU(lnz, 0.0);
    for (int64_t r = 0; r < N; ++r) {
        const int64_t kStart = Lp64[r];
        const int64_t kEnd   = Lp64[r + 1];
        csrRowPtrU[r]        = static_cast<int32_t>(kStart);
        rowBuf.clear();
        for (int64_t k = kStart; k < kEnd; ++k) {
            rowBuf.emplace_back(static_cast<int32_t>(Li64[k]), Lx[k]);
        }
        std::sort(rowBuf.begin(), rowBuf.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        if (rowBuf.empty() || rowBuf.front().first != static_cast<int32_t>(r)) { return false; }
        const double dR = diagD[r];
        for (size_t idx = 0; idx < rowBuf.size(); ++idx) {
            csrColIndU[kStart + idx] = rowBuf[idx].first;
            csrValU[kStart + idx]    = rowBuf[idx].second * dR;
        }
    }
    csrRowPtrU[N] = static_cast<int32_t>(lnz);

    // Deduplicate and sort CSR matrix A while mapping original nonzero indices to deduplicated CSR indices
    std::vector<int32_t> csrRowPtrA(N + 1, 0);
    std::vector<int32_t> csrColIndA;
    std::vector<double>  csrValA;
    csrColIndA.reserve(mObj.ci.size());
    csrValA.reserve(mObj.nz.size());
    std::vector<int32_t> origNzToDedupNz(mObj.nz.size(), -1);
    std::vector<std::pair<int32_t, int64_t>> colOrigPairs;
    for (int64_t r = 0; r < N; ++r) {
        csrRowPtrA[r]        = static_cast<int32_t>(csrColIndA.size());
        const int64_t kStart = mObj.rp[r];
        const int64_t kEnd   = mObj.rp[r + 1];
        colOrigPairs.clear();
        for (int64_t k = kStart; k < kEnd; ++k) {
            colOrigPairs.emplace_back(static_cast<int32_t>(mObj.ci[k]), k);
        }
        std::sort(colOrigPairs.begin(), colOrigPairs.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        for (size_t idx = 0; idx < colOrigPairs.size(); ++idx) {
            const int32_t col   = colOrigPairs[idx].first;
            const int64_t origK = colOrigPairs[idx].second;
            if (!csrColIndA.empty() && static_cast<int32_t>(csrColIndA.size()) > csrRowPtrA[r]
                && csrColIndA.back() == col) {
                csrValA.back()        += mObj.nz[origK];
                origNzToDedupNz[origK] = static_cast<int32_t>(csrValA.size()) - 1;
            } else {
                origNzToDedupNz[origK] = static_cast<int32_t>(csrValA.size());
                csrColIndA.push_back(col);
                csrValA.push_back(mObj.nz[origK]);
            }
        }
    }
    csrRowPtrA[N] = static_cast<int32_t>(csrColIndA.size());

    // Populate device arrays
    std::vector<GpuJJ>     gpuJJs(jjs_.size());
    std::vector<GpuRes>    gpuRess(resistors_.size());
    std::vector<GpuInd>    gpuInds(inductors_.size());
    std::vector<GpuMut>    gpuMuts;
    std::vector<GpuCap>    gpuCaps(capacitors_.size());
    std::vector<GpuVS>     gpuVSs(vsources_.size());
    std::vector<GpuPS>     gpuPSs(psources_.size());
    std::vector<GpuCS>     gpuCSs(mObj.components.currentsources.size());
    std::vector<GpuCCVS>   gpuCCVSs(ccvss_.size());
    std::vector<GpuVCCS>   gpuVCCSs(vccss_.size());
    std::vector<GpuTxHalf> gpuTxHalves;

    for (size_t idx = 0; idx < jjs_.size(); ++idx) {
        const auto& jj   = jjs_[idx];
        const auto& m    = jj.model_;
        GpuJJ&      gjj  = gpuJJs[idx];
        gjj.posIdx       = jj.indexInfo.posIndex_ ? static_cast<int32_t>(jj.indexInfo.posIndex_.value()) : -1;
        gjj.negIdx       = jj.indexInfo.negIndex_ ? static_cast<int32_t>(jj.indexInfo.negIndex_.value()) : -1;
        gjj.curIdx       = static_cast<int32_t>(jj.indexInfo.currentIndex_.value());
        gjj.varIdx       = static_cast<int32_t>(jj.variableIndex_);
        gjj.nzIdx        = origNzToDedupNz[jj.nzBackIndex_];
        gjj.rtype        = m.rtype();
        gjj.tDep         = m.tDep() ? 1 : 0;
        const auto& cpr  = m.cpr();
        gjj.cprLen       = std::min<int32_t>(8, static_cast<int32_t>(cpr.size()));
        for (int32_t h = 0; h < gjj.cprLen; ++h) { gjj.cpr[h] = cpr[h]; }
        gjj.ic           = m.ic();
        gjj.c            = m.c();
        gjj.r0           = m.r0();
        gjj.rn           = m.rn();
        gjj.phiOff       = m.phiOff();
        gjj.t            = m.t();
        gjj.d            = m.d();
        gjj.del          = jj.del_;
        gjj.lowerB       = jj.lowerB_;
        gjj.upperB       = jj.upperB_;
        gjj.gLarge       = jj.gLarge_;
        gjj.negInvSubgap = jj.negInvSubgap_;
        gjj.negInvTrans  = jj.negInvTrans_;
        gjj.negInvNormal = jj.negInvNormal_;
        gjj.pn1          = jj.pn1_;
        gjj.pn2          = jj.pn2_;
        gjj.pn3          = jj.pn3_;
        gjj.pn4          = jj.pn4_;
        gjj.phi0         = jj.phi0_;
        gjj.vn1          = jj.vn1_;
        gjj.vn2          = jj.vn2_;
        gjj.vn3          = jj.vn3_;
        gjj.vn4          = jj.vn4_;
        gjj.vn5          = jj.vn5_;
        gjj.vn6          = jj.vn6_;
        gjj.it           = jj.it_;
        gjj.curNzVal     = jj.matrixInfo.nonZeros_.back();
        gjj.cTerm        = jj.cTerm_;
    }

    for (size_t idx = 0; idx < resistors_.size(); ++idx) {
        const auto& res  = resistors_[idx];
        GpuRes&     gres = gpuRess[idx];
        gres.posIdx      = res.indexInfo.posIndex_ ? static_cast<int32_t>(res.indexInfo.posIndex_.value()) : -1;
        gres.negIdx      = res.indexInfo.negIndex_ ? static_cast<int32_t>(res.indexInfo.negIndex_.value()) : -1;
        gres.curIdx      = static_cast<int32_t>(res.indexInfo.currentIndex_.value());
        gres.pn1         = res.pn1_;
        gres.pn2         = res.pn2_;
    }

    for (size_t idx = 0; idx < inductors_.size(); ++idx) {
        const auto& ind  = inductors_[idx];
        GpuInd&     gind = gpuInds[idx];
        gind.curIdx      = static_cast<int32_t>(ind.indexInfo.currentIndex_.value());
        gind.mutStart    = static_cast<int32_t>(gpuMuts.size());
        gind.L           = ind.netlistInfo.value_;
        gind.In2         = ind.In2_;
        gind.In3         = ind.In3_;
        gind.In4         = ind.In4_;
        for (const auto& m : ind.get_mutualInductance()) {
            GpuMut gmut{};
            gmut.targetIndIdx = static_cast<int32_t>(m.first);
            gmut.targetCurIdx = static_cast<int32_t>(inductors_[m.first].indexInfo.currentIndex_.value());
            gmut.M            = m.second;
            gpuMuts.push_back(gmut);
        }
        gind.mutCount = static_cast<int32_t>(gpuMuts.size()) - gind.mutStart;
    }

    for (size_t idx = 0; idx < capacitors_.size(); ++idx) {
        const auto& cap  = capacitors_[idx];
        GpuCap&     gcap = gpuCaps[idx];
        gcap.posIdx      = cap.indexInfo.posIndex_ ? static_cast<int32_t>(cap.indexInfo.posIndex_.value()) : -1;
        gcap.negIdx      = cap.indexInfo.negIndex_ ? static_cast<int32_t>(cap.indexInfo.negIndex_.value()) : -1;
        gcap.curIdx      = static_cast<int32_t>(cap.indexInfo.currentIndex_.value());
        gcap.pn1         = cap.pn1_;
        gcap.pn2         = cap.pn2_;
        gcap.pn3         = cap.pn3_;
        gcap.pn4         = cap.pn4_;
    }

    for (size_t idx = 0; idx < vsources_.size(); ++idx) {
        const auto& vs  = vsources_[idx];
        GpuVS&      gvs = gpuVSs[idx];
        gvs.posIdx      = vs.indexInfo.posIndex_ ? static_cast<int32_t>(vs.indexInfo.posIndex_.value()) : -1;
        gvs.negIdx      = vs.indexInfo.negIndex_ ? static_cast<int32_t>(vs.indexInfo.negIndex_.value()) : -1;
        gvs.curIdx      = static_cast<int32_t>(vs.indexInfo.currentIndex_.value());
        gvs.srcIdx      = static_cast<int32_t>(vs.sourceIndex_);
        gvs.pn1         = vs.pn1_;
        gvs.pn2         = vs.pn2_;
    }

    for (size_t idx = 0; idx < psources_.size(); ++idx) {
        const auto& ps  = psources_[idx];
        GpuPS&      gps = gpuPSs[idx];
        gps.curIdx      = static_cast<int32_t>(ps.indexInfo.currentIndex_.value());
        gps.srcIdx      = static_cast<int32_t>(ps.sourceIndex_);
    }

    for (size_t idx = 0; idx < mObj.components.currentsources.size(); ++idx) {
        const auto& cs  = mObj.components.currentsources[idx];
        GpuCS&      gcs = gpuCSs[idx];
        gcs.posIdx      = cs.indexInfo.posIndex_ ? static_cast<int32_t>(cs.indexInfo.posIndex_.value()) : -1;
        gcs.negIdx      = cs.indexInfo.negIndex_ ? static_cast<int32_t>(cs.indexInfo.negIndex_.value()) : -1;
        gcs.srcIdx      = static_cast<int32_t>(cs.sourceIndex_);
    }

    for (size_t idx = 0; idx < ccvss_.size(); ++idx) {
        const auto& ccvs  = ccvss_[idx];
        GpuCCVS&    gccvs = gpuCCVSs[idx];
        gccvs.posIdx      = ccvs.indexInfo.posIndex_ ? static_cast<int32_t>(ccvs.indexInfo.posIndex_.value()) : -1;
        gccvs.negIdx      = ccvs.indexInfo.negIndex_ ? static_cast<int32_t>(ccvs.indexInfo.negIndex_.value()) : -1;
        gccvs.curIdx      = static_cast<int32_t>(ccvs.indexInfo.currentIndex_.value());
    }

    for (size_t idx = 0; idx < vccss_.size(); ++idx) {
        const auto& vccs  = vccss_[idx];
        GpuVCCS&    gvccs = gpuVCCSs[idx];
        gvccs.posIdx2     = vccs.posIndex2_ ? static_cast<int32_t>(vccs.posIndex2_.value()) : -1;
        gvccs.negIdx2     = vccs.negIndex2_ ? static_cast<int32_t>(vccs.negIndex2_.value()) : -1;
        gvccs.curIdx      = static_cast<int32_t>(vccs.indexInfo.currentIndex_.value());
    }

    std::vector<GpuTxLine>      gpuTxLines(txlines_.size());
    std::vector<GpuTxHistEntry> gpuTxHist;
    int32_t                     histOff = 0;
    int64_t                     kMin    = simSize_ > 0 ? simSize_ : 1;
    for (size_t idx = 0; idx < txlines_.size(); ++idx) {
        const auto& tx   = txlines_[idx];
        GpuTxLine&  gtx  = gpuTxLines[idx];
        gtx.z0           = tx.netlistInfo.value_;
        gtx.atten        = tx.atten_;
        gtx.k            = tx.timestepDelay_;
        gtx.fracDelay    = tx.fracDelay_;
        gtx.loadedSteps  = tx.loadedSteps_;
        gtx.histOffset   = histOff;
        gtx.histSize     = static_cast<int32_t>(tx.histSize_);
        histOff         += gtx.histSize;
        if (tx.timestepDelay_ < kMin) { kMin = tx.timestepDelay_; }
        for (const auto& h : tx.hist_) { gpuTxHist.push_back({h.v1, h.v2, h.i1, h.i2}); }

        GpuTxHalf p1{};
        p1.txIdx   = static_cast<int32_t>(idx);
        p1.isPort2 = 0;
        p1.posIdx  = tx.indexInfo.posIndex_ ? static_cast<int32_t>(tx.indexInfo.posIndex_.value()) : -1;
        p1.negIdx  = tx.indexInfo.negIndex_ ? static_cast<int32_t>(tx.indexInfo.negIndex_.value()) : -1;
        p1.curIdx  = static_cast<int32_t>(tx.indexInfo.currentIndex_.value());
        p1.n1      = tx.n1_1_;
        p1.n2      = tx.n2_1_;
        gpuTxHalves.push_back(p1);

        GpuTxHalf p2{};
        p2.txIdx   = static_cast<int32_t>(idx);
        p2.isPort2 = 1;
        p2.posIdx  = tx.posIndex2_ ? static_cast<int32_t>(tx.posIndex2_.value()) : -1;
        p2.negIdx  = tx.negIndex2_ ? static_cast<int32_t>(tx.negIndex2_.value()) : -1;
        p2.curIdx  = static_cast<int32_t>(tx.currentIndex2_);
        p2.n1      = tx.n1_2_;
        p2.n2      = tx.n2_2_;
        gpuTxHalves.push_back(p2);
    }

    if (txlines_.empty()) {
        windowSize_ = std::max<int64_t>(1, std::min<int64_t>(simSize_, 1024));
    } else {
        windowSize_ = std::max<int64_t>(1, std::min<int64_t>(simSize_, std::min<int64_t>(kMin, 256)));
    }

    std::vector<GpuRelTrace> gpuRelTraces;
    if (!mObj.relevantTraces.empty()) {
        for (int64_t globR : mObj.relevantIndices) {
            if (globR >= 0 && globR < N) {
                GpuRelTrace grt{};
                grt.localAbsIdx = static_cast<int32_t>(globR);
                grt.traceSlot   = static_cast<int32_t>(gpuRelTraces.size());
                gpuRelTraces.push_back(grt);
            }
        }
    } else {
        for (int64_t globR = 0; globR < N; ++globR) {
            GpuRelTrace grt{};
            grt.localAbsIdx = static_cast<int32_t>(globR);
            grt.traceSlot   = static_cast<int32_t>(gpuRelTraces.size());
            gpuRelTraces.push_back(grt);
        }
    }

    std::vector<double> xInit(x_.begin(), x_.begin() + N);
    cudaSolver_   = std::make_unique<CudaPartitionSolver>();
    const bool ok = cudaSolver_->initialize_monolithic_full(static_cast<int32_t>(N),
                                                            static_cast<int32_t>(mObj.sourcegen.size()),
                                                            static_cast<int32_t>(windowSize_),
                                                            static_cast<int32_t>(gpuRelTraces.size()),
                                                            static_cast<int32_t>(numKeptSteps_),
                                                            simSize_,
                                                            stepSize_,
                                                            (atyp_ == AnalysisType::Voltage) ? 0 : 1,
                                                            csrRowPtrA,
                                                            csrColIndA,
                                                            csrValA,
                                                            csrRowPtrL,
                                                            csrColIndL,
                                                            csrValL,
                                                            csrRowPtrU,
                                                            csrColIndU,
                                                            csrValU,
                                                            P,
                                                            Q,
                                                            xInit,
                                                            gpuJJs,
                                                            gpuRess,
                                                            gpuInds,
                                                            gpuMuts,
                                                            gpuCaps,
                                                            gpuVSs,
                                                            gpuPSs,
                                                            gpuCSs,
                                                            gpuCCVSs,
                                                            gpuVCCSs,
                                                            gpuTxHalves,
                                                            gpuTxLines,
                                                            gpuTxHist,
                                                            gpuRelTraces,
                                                            keptSlot_);
    if (!ok) {
        cudaSolver_.reset();
        return false;
    }
    if (verb_ >= 1) {
        std::cout << "JoSIM: Initialized CUDA Fully GPU-Resident Monolithic Solver (cuSolverRF, N = " << N
                  << ", nnz(L+U) = " << (lnz + unz) << ", window W = " << windowSize_ << ")\n";
    }
    return true;
#else
    (void) mObj;
    return false;
#endif
}

bool Simulation::build_nodal_system(Matrix& mObj) {
#ifndef SLU
    nodalNRed_ = 0;
    nodalPermToSolver_.clear();
    nodalRp_.clear();
    nodalCi_.clear();
    nodalNz_.clear();
    nodalJJs_.clear();
    nodalRess_.clear();
    nodalInds_.clear();
    nodalMuts_.clear();
    nodalCaps_.clear();
    nodalVSs_.clear();
    nodalPSs_.clear();
    nodalCSs_.clear();
    nodalCCVSs_.clear();
    nodalVCCSs_.clear();
    nodalTxHalves_.clear();
    nodalRelTraces_.clear();
    nodalIsDirichletRed_.clear();
    nodalDirichletSign_.clear();
    nodalFixedNz_.clear();
    nodalScaleH_.clear();
    nodalScaleInvH_.clear();
    nodalRLEdges_.clear();
    nodalCapStamps_.clear();
    nodalTxStamps_.clear();
    nodalRelTraceRefs_.clear();
    useNodalPartitions_ = false;
    for (auto& part : nodalPartitions_) {
        if (part.symbolic) { klu_l_free_symbolic(&part.symbolic, &part.common); }
        if (part.numeric) { klu_l_free_numeric(&part.numeric, &part.common); }
    }
    nodalPartitions_.clear();

    const int64_t N      = static_cast<int64_t>(mObj.rp.size()) - 1;
    const int64_t nNodes = static_cast<int64_t>(mObj.nm.size());
    if (N < 4 || nNodes <= 0 || nNodes >= N) { return false; }
    if (hasJJThermalNoise_ || hasResistorThermalNoise_ || hasIndFluxOffset_ || hasInitialConditions_
        || correctorIter_ > 0 || saveStateFile_.has_value() || loadStateFile_.has_value()) {
        return false;
    }
    if (!mObj.components.cccsIndices.empty() || !mObj.components.vcvsIndices.empty()) { return false; }

    auto valid_2term = [](const IndexInfo& info) -> bool {
        if (info.nodeConfig_ == NodeConfig::GND) { return false; }
        if (info.nodeConfig_ == NodeConfig::POSNEG
            && (!info.posIndex_ || !info.negIndex_ || info.posIndex_.value() == info.negIndex_.value())) {
            return false;
        }
        return true;
    };

    for (const auto& jj : jjs_) {
        if (!valid_2term(jj.indexInfo)) { return false; }
    }
    for (const auto& res : resistors_) {
        if (!valid_2term(res.indexInfo)) { return false; }
    }
    for (const auto& cap : capacitors_) {
        if (!valid_2term(cap.indexInfo)) { return false; }
    }
    for (const auto& ind : inductors_) {
        if (!valid_2term(ind.indexInfo)) { return false; }
    }
    for (const auto& vs : vsources_) {
        if (!valid_2term(vs.indexInfo)) { return false; }
    }
    for (const auto& ps : psources_) {
        if (!valid_2term(ps.indexInfo)) { return false; }
    }
    for (const auto& tx : txlines_) {
        if (!valid_2term(tx.indexInfo)) { return false; }
        if (tx.nodeConfig2_ == NodeConfig::GND) { return false; }
        if (tx.nodeConfig2_ == NodeConfig::POSNEG
            && (!tx.posIndex2_ || !tx.negIndex2_ || tx.posIndex2_.value() == tx.negIndex2_.value())) {
            return false;
        }
    }

    std::vector<bool> isRelevantRow(N, mObj.relevantTraces.empty());
    for (int64_t r : mObj.relevantIndices) {
        if (r >= 0 && r < N) { isRelevantRow[r] = true; }
    }

    std::vector<bool>    cannotBeDirichlet(nNodes, false);
    std::vector<int64_t> vsPsCountOnNode(nNodes, 0);
    for (const auto& ccvs : ccvss_) {
        if (ccvs.indexInfo.posIndex_) { cannotBeDirichlet[ccvs.indexInfo.posIndex_.value()] = true; }
        if (ccvs.indexInfo.negIndex_) { cannotBeDirichlet[ccvs.indexInfo.negIndex_.value()] = true; }
        if (ccvs.posIndex2_) { cannotBeDirichlet[ccvs.posIndex2_.value()] = true; }
        if (ccvs.negIndex2_) { cannotBeDirichlet[ccvs.negIndex2_.value()] = true; }
    }
    for (const auto& vccs : vccss_) {
        if (vccs.indexInfo.posIndex_) { cannotBeDirichlet[vccs.indexInfo.posIndex_.value()] = true; }
        if (vccs.indexInfo.negIndex_) { cannotBeDirichlet[vccs.indexInfo.negIndex_.value()] = true; }
    }
    for (const auto& vs : vsources_) {
        if (vs.indexInfo.posIndex_) { ++vsPsCountOnNode[vs.indexInfo.posIndex_.value()]; }
        if (vs.indexInfo.negIndex_) { ++vsPsCountOnNode[vs.indexInfo.negIndex_.value()]; }
    }
    for (const auto& ps : psources_) {
        if (ps.indexInfo.posIndex_) { ++vsPsCountOnNode[ps.indexInfo.posIndex_.value()]; }
        if (ps.indexInfo.negIndex_) { ++vsPsCountOnNode[ps.indexInfo.negIndex_.value()]; }
    }

    std::vector<bool>    isDirichletNode(nNodes, false);
    std::vector<double>  dirichletSign(nNodes, 1.0);
    std::vector<int64_t> vsDirichletNode(vsources_.size(), -1);
    std::vector<int64_t> psDirichletNode(psources_.size(), -1);
    std::vector<bool>    isElimRow(N, false);

    for (size_t vIdx = 0; vIdx < vsources_.size(); ++vIdx) {
        const auto&      vs     = vsources_[vIdx];
        const NodeConfig nc     = vs.indexInfo.nodeConfig_;
        const int64_t    curRow = vs.indexInfo.currentIndex_.value();
        if ((nc == NodeConfig::POSGND || nc == NodeConfig::GNDNEG) && !isRelevantRow[curRow]) {
            const int64_t node = (nc == NodeConfig::POSGND) ? vs.indexInfo.posIndex_.value()
                                                            : vs.indexInfo.negIndex_.value();
            if (node >= 0 && node < nNodes && !cannotBeDirichlet[node] && vsPsCountOnNode[node] == 1
                && !isDirichletNode[node]) {
                isDirichletNode[node] = true;
                dirichletSign[node]   = (nc == NodeConfig::POSGND) ? 1.0 : -1.0;
                vsDirichletNode[vIdx] = node;
                isElimRow[curRow]     = true;
            }
        }
    }
    for (size_t pIdx = 0; pIdx < psources_.size(); ++pIdx) {
        const auto&      ps     = psources_[pIdx];
        const NodeConfig nc     = ps.indexInfo.nodeConfig_;
        const int64_t    curRow = ps.indexInfo.currentIndex_.value();
        if ((nc == NodeConfig::POSGND || nc == NodeConfig::GNDNEG) && !isRelevantRow[curRow]) {
            const int64_t node = (nc == NodeConfig::POSGND) ? ps.indexInfo.posIndex_.value()
                                                            : ps.indexInfo.negIndex_.value();
            if (node >= 0 && node < nNodes && !cannotBeDirichlet[node] && vsPsCountOnNode[node] == 1
                && !isDirichletNode[node]) {
                isDirichletNode[node] = true;
                dirichletSign[node]   = (nc == NodeConfig::POSGND) ? 1.0 : -1.0;
                psDirichletNode[pIdx] = node;
                isElimRow[curRow]     = true;
            }
        }
    }

    for (const auto& jj : jjs_) {
        isElimRow[jj.variableIndex_]                    = true;
        isElimRow[jj.indexInfo.currentIndex_.value()]   = true;
    }
    for (const auto& res : resistors_) {
        isElimRow[res.indexInfo.currentIndex_.value()] = true;
    }
    for (const auto& cap : capacitors_) {
        isElimRow[cap.indexInfo.currentIndex_.value()] = true;
    }
    for (const auto& ind : inductors_) {
        if (ind.get_mutualInductance().empty()) {
            isElimRow[ind.indexInfo.currentIndex_.value()] = true;
        }
    }
    for (const auto& tx : txlines_) {
        isElimRow[tx.indexInfo.currentIndex_.value()] = true;
        isElimRow[tx.currentIndex2_]                  = true;
    }

    // Series R + L / R/L-chain internal node elimination (#1):
    // Any non-Dirichlet, non-printed internal node m in [0, nNodes) that has
    // exact degree 2 across the entire circuit and whose two incident branches
    // are reducible resistors or uncoupled inductors connecting distinct outer
    // endpoints u != v can be eliminated from A_red by combining the two
    // impedances in series: Z_eff = Z_1 + Z_2.
    std::vector<uint8_t> isPrintedNode(static_cast<size_t>(nNodes), 0);
    for (const auto& t : mObj.relevantTraces) {
        if (t.index1 && t.index1.value() >= 0 && t.index1.value() < nNodes) {
            isPrintedNode[t.index1.value()] = 1;
        }
        if (t.index2 && t.index2.value() >= 0 && t.index2.value() < nNodes) {
            isPrintedNode[t.index2.value()] = 1;
        }
    }

    std::vector<int32_t> nodeTotalDeg(static_cast<size_t>(nNodes), 0);
    auto bump_node_deg = [&](const int_o& optN) {
        if (optN && optN.value() >= 0 && optN.value() < nNodes) {
            nodeTotalDeg[optN.value()]++;
        }
    };
    for (const auto& jj : jjs_) {
        bump_node_deg(jj.indexInfo.posIndex_);
        bump_node_deg(jj.indexInfo.negIndex_);
    }
    for (const auto& res : resistors_) {
        bump_node_deg(res.indexInfo.posIndex_);
        bump_node_deg(res.indexInfo.negIndex_);
    }
    for (const auto& cap : capacitors_) {
        bump_node_deg(cap.indexInfo.posIndex_);
        bump_node_deg(cap.indexInfo.negIndex_);
    }
    for (const auto& ind : inductors_) {
        bump_node_deg(ind.indexInfo.posIndex_);
        bump_node_deg(ind.indexInfo.negIndex_);
    }
    for (const auto& tx : txlines_) {
        bump_node_deg(tx.indexInfo.posIndex_);
        bump_node_deg(tx.indexInfo.negIndex_);
        bump_node_deg(tx.posIndex2_);
        bump_node_deg(tx.negIndex2_);
    }
    for (const auto& vs : vsources_) {
        bump_node_deg(vs.indexInfo.posIndex_);
        bump_node_deg(vs.indexInfo.negIndex_);
    }
    for (const auto& ps : psources_) {
        bump_node_deg(ps.indexInfo.posIndex_);
        bump_node_deg(ps.indexInfo.negIndex_);
    }
    for (const auto& cs : mObj.components.currentsources) {
        bump_node_deg(cs.indexInfo.posIndex_);
        bump_node_deg(cs.indexInfo.negIndex_);
    }
    for (const auto& ccvs : ccvss_) {
        bump_node_deg(ccvs.indexInfo.posIndex_);
        bump_node_deg(ccvs.indexInfo.negIndex_);
        bump_node_deg(ccvs.posIndex2_);
        bump_node_deg(ccvs.negIndex2_);
    }
    for (const auto& vccs : vccss_) {
        bump_node_deg(vccs.indexInfo.posIndex_);
        bump_node_deg(vccs.indexInfo.negIndex_);
        bump_node_deg(vccs.posIndex2_);
        bump_node_deg(vccs.negIndex2_);
    }

    struct RLSuperEdge {
        int64_t                                 posNode = -1;
        int64_t                                 negNode = -1;
        double                                  zR      = 0.0;
        double                                  zL      = 0.0;
        double                                  Ltot    = 0.0;
        int32_t                                 resIdx  = -1;
        int32_t                                 indIdx  = -1;
        bool                                    active  = true;
        std::vector<std::pair<int32_t, double>> resParts;
        std::vector<std::pair<int32_t, double>> indParts;
        std::vector<std::pair<int32_t, double>> indLParts;
    };
    std::vector<RLSuperEdge> rlEdges;
    rlEdges.reserve(resistors_.size() + inductors_.size());
    std::vector<std::vector<int32_t>> nodeRLEdges(static_cast<size_t>(nNodes));

    std::vector<uint8_t> resSuppressed(resistors_.size(), 0);
    std::vector<int_o>   resEffPos(resistors_.size());
    std::vector<int_o>   resEffNeg(resistors_.size());
    std::vector<double>  resEffG(resistors_.size(), 0.0);
    std::vector<double>  resEffAlpha(resistors_.size(), 1.0);

    std::vector<uint8_t> indSuppressed(inductors_.size(), 0);
    std::vector<int_o>   indEffPos(inductors_.size());
    std::vector<int_o>   indEffNeg(inductors_.size());
    std::vector<double>  indEffG(inductors_.size(), 0.0);
    std::vector<double>  indEffL(inductors_.size(), 0.0);

    for (size_t idx = 0; idx < resistors_.size(); ++idx) {
        const auto& res  = resistors_[idx];
        resEffPos[idx]   = res.indexInfo.posIndex_;
        resEffNeg[idx]   = res.indexInfo.negIndex_;
        resEffG[idx]     = -1.0 / res.matrixInfo.nonZeros_.back();
        resEffAlpha[idx] = 1.0;

        RLSuperEdge e;
        e.posNode = res.indexInfo.posIndex_ ? res.indexInfo.posIndex_.value() : -1;
        e.negNode = res.indexInfo.negIndex_ ? res.indexInfo.negIndex_.value() : -1;
        e.zR      = -res.matrixInfo.nonZeros_.back();
        e.resIdx  = static_cast<int32_t>(idx);
        e.resParts.emplace_back(static_cast<int32_t>(idx), e.zR);
        const int32_t eIdx = static_cast<int32_t>(rlEdges.size());
        rlEdges.push_back(e);
        if (e.posNode >= 0) { nodeRLEdges[e.posNode].push_back(eIdx); }
        if (e.negNode >= 0 && e.negNode != e.posNode) { nodeRLEdges[e.negNode].push_back(eIdx); }
    }
    std::vector<uint8_t> nodeHasCoupledInd(static_cast<size_t>(nNodes), 0);
    for (size_t idx = 0; idx < inductors_.size(); ++idx) {
        const auto& ind = inductors_[idx];
        indEffPos[idx]  = ind.indexInfo.posIndex_;
        indEffNeg[idx]  = ind.indexInfo.negIndex_;
        indEffL[idx]    = ind.netlistInfo.value_;
        if (ind.get_mutualInductance().empty()) {
            indEffG[idx] = -1.0 / ind.matrixInfo.nonZeros_.back();
            RLSuperEdge e;
            e.posNode = ind.indexInfo.posIndex_ ? ind.indexInfo.posIndex_.value() : -1;
            e.negNode = ind.indexInfo.negIndex_ ? ind.indexInfo.negIndex_.value() : -1;
            e.zL      = -ind.matrixInfo.nonZeros_.back();
            e.Ltot    = ind.netlistInfo.value_;
            e.indIdx  = static_cast<int32_t>(idx);
            e.indParts.emplace_back(static_cast<int32_t>(idx), e.zL);
            e.indLParts.emplace_back(static_cast<int32_t>(idx), e.Ltot);
            const int32_t eIdx = static_cast<int32_t>(rlEdges.size());
            rlEdges.push_back(e);
            if (e.posNode >= 0) { nodeRLEdges[e.posNode].push_back(eIdx); }
            if (e.negNode >= 0 && e.negNode != e.posNode) { nodeRLEdges[e.negNode].push_back(eIdx); }
        } else {
            if (ind.indexInfo.posIndex_) { nodeHasCoupledInd[ind.indexInfo.posIndex_.value()] = 1; }
            if (ind.indexInfo.negIndex_) { nodeHasCoupledInd[ind.indexInfo.negIndex_.value()] = 1; }
        }
    }

    const auto rlEdgesInit     = rlEdges;
    const auto nodeRLEdgesInit = nodeRLEdges;
    const auto isElimRowInit   = isElimRow;
    const auto resEffPosInit   = resEffPos;
    const auto resEffNegInit   = resEffNeg;
    const auto resEffGInit     = resEffG;
    const auto indEffPosInit   = indEffPos;
    const auto indEffNegInit   = indEffNeg;
    const auto indEffGInit     = indEffG;
    const auto indEffLInit     = indEffL;

    auto build_reduced_graph = [&](int level, int64_t& outPureLLCount) -> bool {
        outPureLLCount = 0;
        rlEdges        = rlEdgesInit;
        nodeRLEdges    = nodeRLEdgesInit;
        isElimRow      = isElimRowInit;
        resEffPos      = resEffPosInit;
        resEffNeg      = resEffNegInit;
        resEffG        = resEffGInit;
        resEffAlpha.assign(resistors_.size(), 1.0);
        resSuppressed.assign(resistors_.size(), 0);
        indEffPos = indEffPosInit;
        indEffNeg = indEffNegInit;
        indEffG   = indEffGInit;
        indEffL   = indEffLInit;
        indSuppressed.assign(inductors_.size(), 0);

        for (int64_t m = 0; m < nNodes; ++m) {
            if (isDirichletNode[m] || isRelevantRow[m] || nodeTotalDeg[m] != 2) { continue; }
            int32_t e1Idx       = -1;
            int32_t e2Idx       = -1;
            int32_t activeCount = 0;
            for (int32_t eIdx : nodeRLEdges[m]) {
                if (rlEdges[eIdx].active) {
                    if (activeCount == 0) {
                        e1Idx = eIdx;
                    } else if (activeCount == 1) {
                        e2Idx = eIdx;
                    }
                    activeCount++;
                }
            }
            if (activeCount != 2 || e1Idx < 0 || e2Idx < 0 || e1Idx == e2Idx) { continue; }
            RLSuperEdge& e1 = rlEdges[e1Idx];
            RLSuperEdge& e2 = rlEdges[e2Idx];
            if (e1.posNode == e1.negNode || e2.posNode == e2.negNode) { continue; }

            const int64_t u        = (e1.posNode == m) ? e1.negNode : e1.posNode;
            const int64_t v        = (e2.posNode == m) ? e2.negNode : e2.posNode;
            if (u == v) { continue; }
            const bool    uCoupled = (u >= 0) && (nodeHasCoupledInd[u] != 0);
            const bool    vCoupled = (v >= 0) && (nodeHasCoupledInd[v] != 0);
            if (level <= 1) {
                if (e1.resIdx < 0 && e2.resIdx < 0) { continue; }
                if (e1.indIdx >= 0 && e2.indIdx >= 0 && uCoupled && vCoupled) { continue; }
            } else {
                if (e1.resIdx < 0 && e2.resIdx < 0 && (uCoupled || vCoupled)) { continue; }
                if (e1.indIdx >= 0 && e2.indIdx >= 0 && uCoupled && vCoupled) { continue; }
            }
            // Do not merge across m if either incident branch's current is directly requested by .print
            if (e1.resIdx >= 0 && isRelevantRow[resistors_[e1.resIdx].indexInfo.currentIndex_.value()]) { continue; }
            if (e2.resIdx >= 0 && isRelevantRow[resistors_[e2.resIdx].indexInfo.currentIndex_.value()]) { continue; }
            if (e1.indIdx >= 0 && isRelevantRow[inductors_[e1.indIdx].indexInfo.currentIndex_.value()]) { continue; }
            if (e2.indIdx >= 0 && isRelevantRow[inductors_[e2.indIdx].indexInfo.currentIndex_.value()]) { continue; }

            if (e1.resIdx < 0 && e2.resIdx < 0) { ++outPureLLCount; }

            // Merge e2 into e1 across node m (oriented from u -> v)
            if (e1.resIdx >= 0 && e2.resIdx >= 0) {
                resSuppressed[e2.resIdx] = 1;
            } else if (e1.resIdx < 0 && e2.resIdx >= 0) {
                e1.resIdx = e2.resIdx;
            }
            if (e1.indIdx >= 0 && e2.indIdx >= 0) {
                indSuppressed[e2.indIdx] = 1;
            } else if (e1.indIdx < 0 && e2.indIdx >= 0) {
                e1.indIdx = e2.indIdx;
            }
            if (!e2.resParts.empty()) { e1.resParts.insert(e1.resParts.end(), e2.resParts.begin(), e2.resParts.end()); }
            if (!e2.indParts.empty()) {
                e1.indParts.insert(e1.indParts.end(), e2.indParts.begin(), e2.indParts.end());
                e1.indLParts.insert(e1.indLParts.end(), e2.indLParts.begin(), e2.indLParts.end());
            }

            e1.posNode   = u;
            e1.negNode   = v;
            e1.zR       += e2.zR;
            e1.zL       += e2.zL;
            e1.Ltot     += e2.Ltot;
            e2.active    = false;
            isElimRow[m] = true;

            if (v >= 0) { nodeRLEdges[v].push_back(e1Idx); }
        }

        for (const auto& e : rlEdges) {
            if (!e.active) { continue; }
            const double zTot = e.zR + e.zL;
            if (zTot <= 0.0) { continue; }
            const double gEff = 1.0 / zTot;
            const int_o  pOpt = (e.posNode >= 0) ? int_o(e.posNode) : std::nullopt;
            const int_o  qOpt = (e.negNode >= 0) ? int_o(e.negNode) : std::nullopt;
            if (e.resIdx >= 0) {
                resEffPos[e.resIdx]   = pOpt;
                resEffNeg[e.resIdx]   = qOpt;
                resEffG[e.resIdx]     = gEff;
                resEffAlpha[e.resIdx] = e.zR / zTot;
            }
            if (e.indIdx >= 0) {
                indEffPos[e.indIdx] = pOpt;
                indEffNeg[e.indIdx] = qOpt;
                indEffG[e.indIdx]   = gEff;
                indEffL[e.indIdx]   = e.Ltot;
            }
        }

        nodalPermToSolver_.assign(static_cast<size_t>(N), -1);
        int32_t nextRed = 0;
        for (int64_t r = 0; r < N; ++r) {
            if (!isElimRow[r]) { nodalPermToSolver_[r] = nextRed++; }
        }
        nodalNRed_       = nextRed;
        int32_t nextElim = nodalNRed_;
        for (int64_t r = 0; r < N; ++r) {
            if (isElimRow[r]) { nodalPermToSolver_[r] = nextElim++; }
        }

        nodalIsDirichletRed_.assign(static_cast<size_t>(nodalNRed_), 0);
        nodalDirichletSign_.assign(static_cast<size_t>(nodalNRed_), 1.0);
        for (int64_t n = 0; n < nNodes; ++n) {
            if (!isElimRow[n] && isDirichletNode[n]) {
                const int32_t redR         = nodalPermToSolver_[n];
                nodalIsDirichletRed_[redR] = 1;
                nodalDirichletSign_[redR]  = dirichletSign[n];
            }
        }

        std::vector<std::vector<std::pair<int32_t, double>>> rowEntries(static_cast<size_t>(nodalNRed_));
        for (int64_t origR = 0; origR < N; ++origR) {
            if (isElimRow[origR]) { continue; }
            const int32_t redR = nodalPermToSolver_[origR];
            if (origR < nNodes && isDirichletNode[origR]) {
                rowEntries[redR].emplace_back(redR, dirichletSign[origR]);
                continue;
            }
            const int64_t kStart = mObj.rp[origR];
            const int64_t kEnd   = mObj.rp[origR + 1];
            for (int64_t k = kStart; k < kEnd; ++k) {
                const int64_t origC = mObj.ci[k];
                if (origC >= 0 && origC < N && !isElimRow[origC]) {
                    rowEntries[redR].emplace_back(nodalPermToSolver_[origC], mObj.nz[k]);
                }
            }
        }

        auto stamp_nodal_conductance = [&](const int_o& posOpt, const int_o& negOpt, double g) {
            const int64_t pOrig = posOpt ? posOpt.value() : -1;
            const int64_t qOrig = negOpt ? negOpt.value() : -1;
            const int32_t p     = (pOrig >= 0) ? nodalPermToSolver_[pOrig] : -1;
            const int32_t q     = (qOrig >= 0) ? nodalPermToSolver_[qOrig] : -1;
            if (pOrig >= 0 && !isDirichletNode[pOrig]) {
                rowEntries[p].emplace_back(p, g);
                if (q >= 0) { rowEntries[p].emplace_back(q, -g); }
            }
            if (qOrig >= 0 && !isDirichletNode[qOrig]) {
                rowEntries[q].emplace_back(q, g);
                if (p >= 0) { rowEntries[q].emplace_back(p, -g); }
            }
        };

        for (const auto& jj : jjs_) {
            const double gVar   = 1.0 / jj.phaseConst_;
            const double gScale = (atyp_ == AnalysisType::Phase) ? gVar : 1.0;
            const double gCur   = -1.0 / jj.matrixInfo.nonZeros_.back();
            stamp_nodal_conductance(jj.indexInfo.posIndex_, jj.indexInfo.negIndex_, gScale * gCur);
        }
        for (const auto& e : rlEdges) {
            if (!e.active) { continue; }
            const double zTot = e.zR + e.zL;
            if (zTot <= 0.0) { continue; }
            const int_o pOpt = (e.posNode >= 0) ? int_o(e.posNode) : std::nullopt;
            const int_o qOpt = (e.negNode >= 0) ? int_o(e.negNode) : std::nullopt;
            stamp_nodal_conductance(pOpt, qOpt, 1.0 / zTot);
        }
        for (const auto& cap : capacitors_) {
            const double gCap = -1.0 / cap.matrixInfo.nonZeros_.back();
            stamp_nodal_conductance(cap.indexInfo.posIndex_, cap.indexInfo.negIndex_, gCap);
        }
        for (const auto& tx : txlines_) {
            const double gTx = -1.0 / tx.matrixInfo.nonZeros_.back();
            stamp_nodal_conductance(tx.indexInfo.posIndex_, tx.indexInfo.negIndex_, gTx);
            stamp_nodal_conductance(tx.posIndex2_, tx.negIndex2_, gTx);
        }

        nodalCi_.clear();
        nodalNz_.clear();
        nodalRp_.assign(static_cast<size_t>(nodalNRed_ + 1), 0);
        for (int32_t r = 0; r < nodalNRed_; ++r) {
            nodalRp_[r]   = static_cast<int64_t>(nodalCi_.size());
            auto& entries = rowEntries[r];
            if (entries.empty()) { return false; }
            std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (const auto& kv : entries) {
                if (!nodalCi_.empty() && static_cast<int64_t>(nodalCi_.size()) > nodalRp_[r]
                    && nodalCi_.back() == static_cast<int64_t>(kv.first)) {
                    nodalNz_.back() += kv.second;
                } else {
                    nodalCi_.push_back(static_cast<int64_t>(kv.first));
                    nodalNz_.push_back(kv.second);
                }
            }
        }
        nodalRp_[nodalNRed_] = static_cast<int64_t>(nodalCi_.size());
        return true;
    };

    int64_t pureLLCount = 0;
    if (nodalLevel_ == 1) {
        if (!build_reduced_graph(1, pureLLCount)) { return false; }
    } else if (nodalLevel_ == 2) {
        if (!build_reduced_graph(2, pureLLCount)) { return false; }
    } else {
        if (!build_reduced_graph(2, pureLLCount)) { return false; }
        if (pureLLCount > 0 && !gpu_) {
            klu_l_common c2{};
            klu_l_defaults(&c2);
            klu_l_symbolic* sym2 = klu_l_analyze(nodalNRed_, nodalRp_.data(), nodalCi_.data(), &c2);
            klu_l_numeric*  num2
                    = sym2 ? klu_l_factor(nodalRp_.data(), nodalCi_.data(), nodalNz_.data(), sym2, &c2) : nullptr;
            const int64_t nnz2 = (num2 && c2.status == KLU_OK) ? (num2->lnz + num2->unz) : INT64_MAX;
            if (num2) { klu_l_free_numeric(&num2, &c2); }
            if (sym2) { klu_l_free_symbolic(&sym2, &c2); }

            auto    rlEdges2             = std::move(rlEdges);
            auto    nodeRLEdges2         = std::move(nodeRLEdges);
            auto    isElimRow2           = std::move(isElimRow);
            auto    resSuppressed2       = std::move(resSuppressed);
            auto    resEffPos2           = std::move(resEffPos);
            auto    resEffNeg2           = std::move(resEffNeg);
            auto    resEffG2             = std::move(resEffG);
            auto    resEffAlpha2         = std::move(resEffAlpha);
            auto    indSuppressed2       = std::move(indSuppressed);
            auto    indEffPos2           = std::move(indEffPos);
            auto    indEffNeg2           = std::move(indEffNeg);
            auto    indEffG2             = std::move(indEffG);
            auto    indEffL2             = std::move(indEffL);
            int32_t nodalNRed2           = nodalNRed_;
            auto    nodalPermToSolver2   = std::move(nodalPermToSolver_);
            auto    nodalIsDirichletRed2 = std::move(nodalIsDirichletRed_);
            auto    nodalDirichletSign2  = std::move(nodalDirichletSign_);
            auto    nodalRp2             = std::move(nodalRp_);
            auto    nodalCi2             = std::move(nodalCi_);
            auto    nodalNz2             = std::move(nodalNz_);

            int64_t dummyLL = 0;
            if (!build_reduced_graph(1, dummyLL)) { return false; }
            klu_l_common c1{};
            klu_l_defaults(&c1);
            klu_l_symbolic* sym1 = klu_l_analyze(nodalNRed_, nodalRp_.data(), nodalCi_.data(), &c1);
            klu_l_numeric*  num1
                    = sym1 ? klu_l_factor(nodalRp_.data(), nodalCi_.data(), nodalNz_.data(), sym1, &c1) : nullptr;
            const int64_t nnz1 = (num1 && c1.status == KLU_OK) ? (num1->lnz + num1->unz) : INT64_MAX;
            if (num1) { klu_l_free_numeric(&num1, &c1); }
            if (sym1) { klu_l_free_symbolic(&sym1, &c1); }

            if (nnz2 <= nnz1) {
                rlEdges              = std::move(rlEdges2);
                nodeRLEdges          = std::move(nodeRLEdges2);
                isElimRow            = std::move(isElimRow2);
                resSuppressed        = std::move(resSuppressed2);
                resEffPos            = std::move(resEffPos2);
                resEffNeg            = std::move(resEffNeg2);
                resEffG              = std::move(resEffG2);
                resEffAlpha          = std::move(resEffAlpha2);
                indSuppressed        = std::move(indSuppressed2);
                indEffPos            = std::move(indEffPos2);
                indEffNeg            = std::move(indEffNeg2);
                indEffG              = std::move(indEffG2);
                indEffL              = std::move(indEffL2);
                nodalNRed_           = nodalNRed2;
                nodalPermToSolver_   = std::move(nodalPermToSolver2);
                nodalIsDirichletRed_ = std::move(nodalIsDirichletRed2);
                nodalDirichletSign_  = std::move(nodalDirichletSign2);
                nodalRp_             = std::move(nodalRp2);
                nodalCi_             = std::move(nodalCi2);
                nodalNz_             = std::move(nodalNz2);
            }
        }
    }

    auto find_csr_idx = [&](int64_t origRow, int64_t origCol) -> int32_t {
        if (origRow < 0 || origRow >= nNodes || origCol < 0 || origCol >= nNodes
            || isDirichletNode[origRow] || isElimRow[origRow] || isElimRow[origCol]) {
            return -1;
        }
        const int32_t row     = nodalPermToSolver_[origRow];
        const int64_t col     = static_cast<int64_t>(nodalPermToSolver_[origCol]);
        const auto    itBegin = nodalCi_.begin() + nodalRp_[row];
        const auto    itEnd   = nodalCi_.begin() + nodalRp_[row + 1];
        const auto    it      = std::lower_bound(itBegin, itEnd, col);
        if (it == itEnd || *it != col) { return -1; }
        return static_cast<int32_t>(std::distance(nodalCi_.begin(), it));
    };

    auto find_any_csr_idx = [&](int32_t redRow, int32_t redCol) -> int32_t {
        if (redRow < 0 || redRow >= nodalNRed_ || redCol < 0 || redCol >= nodalNRed_) { return -1; }
        const auto itBegin = nodalCi_.begin() + nodalRp_[redRow];
        const auto itEnd   = nodalCi_.begin() + nodalRp_[redRow + 1];
        const auto it      = std::lower_bound(itBegin, itEnd, static_cast<int64_t>(redCol));
        if (it == itEnd || *it != static_cast<int64_t>(redCol)) { return -1; }
        return static_cast<int32_t>(std::distance(nodalCi_.begin(), it));
    };

    std::vector<uint8_t> isCoupledIndRow(static_cast<size_t>(N), 0);
    for (const auto& ind : inductors_) {
        if (!ind.get_mutualInductance().empty()) {
            isCoupledIndRow[ind.indexInfo.currentIndex_.value()] = 1;
        }
    }
    nodalFixedNz_.assign(nodalNz_.size(), 0.0);
    nodalScaleH_.clear();
    nodalScaleInvH_.clear();
    for (int64_t origR = 0; origR < N; ++origR) {
        if (isElimRow[origR]) { continue; }
        const int32_t redR = nodalPermToSolver_[origR];
        if (origR < nNodes && isDirichletNode[origR]) {
            const int32_t cIdx = find_any_csr_idx(redR, redR);
            if (cIdx >= 0) { nodalFixedNz_[cIdx] += dirichletSign[origR]; }
            continue;
        }
        const int64_t kStart = mObj.rp[origR];
        const int64_t kEnd   = mObj.rp[origR + 1];
        for (int64_t k = kStart; k < kEnd; ++k) {
            const int64_t origC = mObj.ci[k];
            if (origC >= 0 && origC < N && !isElimRow[origC]) {
                const int32_t cIdx = find_any_csr_idx(redR, nodalPermToSolver_[origC]);
                if (cIdx >= 0) {
                    if (origR >= nNodes && origC >= nNodes) {
                        if (atyp_ == AnalysisType::Voltage && isCoupledIndRow[origR]) {
                            nodalScaleInvH_.emplace_back(cIdx, mObj.nz[k]);
                        } else if (atyp_ == AnalysisType::Phase && !isCoupledIndRow[origR]) {
                            nodalScaleH_.emplace_back(cIdx, mObj.nz[k]);
                        } else {
                            nodalFixedNz_[cIdx] += mObj.nz[k];
                        }
                    } else {
                        nodalFixedNz_[cIdx] += mObj.nz[k];
                    }
                }
            }
        }
    }

    auto encode_node = [&](const int_o& optNode) -> int32_t {
        if (!optNode) { return -1; }
        const int64_t origP = optNode.value();
        const int32_t p     = nodalPermToSolver_[origP];
        return isDirichletNode[origP] ? -(p + 2) : p;
    };

    std::vector<GpuRelTrace>      traceDescByOrigRow(static_cast<size_t>(N));
    std::vector<NodalRelTraceRef> traceRefByOrigRow(static_cast<size_t>(N));
    for (int64_t r = 0; r < N; ++r) {
        traceDescByOrigRow[r].localAbsIdx = nodalPermToSolver_[r];
        traceDescByOrigRow[r].traceType   = 0;
    }

    nodalJJs_.resize(jjs_.size());
    for (size_t idx = 0; idx < jjs_.size(); ++idx) {
        const auto&   jj  = jjs_[idx];
        const auto&   m   = jj.model_;
        GpuJJ&        gjj = nodalJJs_[idx];
        const int64_t p   = jj.indexInfo.posIndex_ ? jj.indexInfo.posIndex_.value() : -1;
        const int64_t q   = jj.indexInfo.negIndex_ ? jj.indexInfo.negIndex_.value() : -1;
        gjj.posIdx        = encode_node(jj.indexInfo.posIndex_);
        gjj.negIdx        = encode_node(jj.indexInfo.negIndex_);
        gjj.curIdx        = nodalPermToSolver_[jj.indexInfo.currentIndex_.value()];
        gjj.varIdx        = nodalPermToSolver_[jj.variableIndex_];
        gjj.nzIdxPP       = find_csr_idx(p, p);
        gjj.nzIdxQQ       = find_csr_idx(q, q);
        gjj.nzIdxPQ       = find_csr_idx(p, q);
        gjj.nzIdxQP       = find_csr_idx(q, p);
        gjj.gVar          = 1.0 / jj.phaseConst_;
        gjj.gScale        = (atyp_ == AnalysisType::Phase) ? gjj.gVar : 1.0;
        gjj.rtype         = m.rtype();
        gjj.tDep          = m.tDep() ? 1 : 0;
        const auto& cpr   = m.cpr();
        gjj.cprLen        = std::min<int32_t>(8, static_cast<int32_t>(cpr.size()));
        for (int32_t h = 0; h < gjj.cprLen; ++h) { gjj.cpr[h] = cpr[h]; }
        gjj.ic            = m.ic();
        gjj.c             = m.c();
        gjj.r0            = m.r0();
        gjj.rn            = m.rn();
        gjj.phiOff        = m.phiOff();
        gjj.t             = m.t();
        gjj.d             = m.d();
        gjj.del           = jj.del_;
        gjj.lowerB        = jj.lowerB_;
        gjj.upperB        = jj.upperB_;
        gjj.gLarge        = jj.gLarge_;
        gjj.negInvSubgap  = jj.negInvSubgap_;
        gjj.negInvTrans   = jj.negInvTrans_;
        gjj.negInvNormal  = jj.negInvNormal_;
        gjj.pn1           = jj.pn1_;
        gjj.pn2           = jj.pn2_;
        gjj.pn3           = jj.pn3_;
        gjj.pn4           = jj.pn4_;
        gjj.phi0          = jj.phi0_;
        gjj.vn1           = jj.vn1_;
        gjj.vn2           = jj.vn2_;
        gjj.vn3           = jj.vn3_;
        gjj.vn4           = jj.vn4_;
        gjj.vn5           = jj.vn5_;
        gjj.vn6           = jj.vn6_;
        gjj.it            = jj.it_;
        gjj.curNzVal      = jj.matrixInfo.nonZeros_.back();
        gjj.cTerm         = jj.cTerm_;

        GpuRelTrace& tv = traceDescByOrigRow[jj.variableIndex_];
        tv.localAbsIdx  = gjj.varIdx;
        tv.traceType    = 1;
        tv.posIdx       = gjj.posIdx;
        tv.negIdx       = gjj.negIdx;
        tv.jjIdx        = static_cast<int32_t>(idx);
        tv.gBranch      = gjj.gVar;

        GpuRelTrace& tc = traceDescByOrigRow[jj.indexInfo.currentIndex_.value()];
        tc.localAbsIdx  = gjj.curIdx;
        tc.traceType    = 2;
        tc.posIdx       = gjj.posIdx;
        tc.negIdx       = gjj.negIdx;
        tc.jjIdx        = static_cast<int32_t>(idx);
        tc.gBranch      = gjj.gScale;
    }

    std::vector<int32_t> resOldToNew(resistors_.size(), -1);
    nodalRess_.clear();
    nodalRess_.reserve(resistors_.size());
    for (size_t idx = 0; idx < resistors_.size(); ++idx) {
        if (resSuppressed[idx]) { continue; }
        const auto& res  = resistors_[idx];
        resOldToNew[idx] = static_cast<int32_t>(nodalRess_.size());
        GpuRes      gres{};
        gres.posIdx     = encode_node(resEffPos[idx]);
        gres.negIdx     = encode_node(resEffNeg[idx]);
        gres.curIdx     = nodalPermToSolver_[res.indexInfo.currentIndex_.value()];
        gres.pn1        = res.pn1_;
        gres.pn2        = res.pn2_;
        gres.g          = resEffG[idx];
        gres.alpha      = resEffAlpha[idx];
        nodalRess_.push_back(gres);

        GpuRelTrace& tc = traceDescByOrigRow[res.indexInfo.currentIndex_.value()];
        tc.localAbsIdx  = gres.curIdx;
        tc.traceType    = 3;
        tc.posIdx       = gres.posIdx;
        tc.negIdx       = gres.negIdx;
        tc.gBranch      = gres.g;
        traceRefByOrigRow[res.indexInfo.currentIndex_.value()] = NodalRelTraceRef{1, resOldToNew[idx]};
    }

    // Build old-to-new inductor index map (coupled inductors are never suppressed)
    std::vector<int32_t> indOldToNew(inductors_.size(), -1);
    nodalInds_.clear();
    nodalInds_.reserve(inductors_.size());
    for (size_t idx = 0; idx < inductors_.size(); ++idx) {
        if (indSuppressed[idx]) { continue; }
        indOldToNew[idx] = static_cast<int32_t>(nodalInds_.size());
        nodalInds_.emplace_back();
    }
    nodalCoupledIndStamps_.clear();
    nodalCoupledMutStamps_.clear();
    for (size_t idx = 0; idx < inductors_.size(); ++idx) {
        if (indSuppressed[idx]) { continue; }
        const auto& ind  = inductors_[idx];
        GpuInd&     gind = nodalInds_[indOldToNew[idx]];
        gind.posIdx      = encode_node(indEffPos[idx]);
        gind.negIdx      = encode_node(indEffNeg[idx]);
        gind.curIdx      = nodalPermToSolver_[ind.indexInfo.currentIndex_.value()];
        gind.mutStart    = static_cast<int32_t>(nodalMuts_.size());
        gind.L           = indEffL[idx];
        gind.In2         = ind.In2_;
        gind.In3         = ind.In3_;
        gind.In4         = ind.In4_;
        if (ind.get_mutualInductance().empty()) {
            gind.g          = indEffG[idx];
            gind.mutCount   = 0;
            GpuRelTrace& tc = traceDescByOrigRow[ind.indexInfo.currentIndex_.value()];
            tc.localAbsIdx  = gind.curIdx;
            tc.traceType    = 3;
            tc.posIdx       = gind.posIdx;
            tc.negIdx       = gind.negIdx;
            tc.gBranch      = gind.g;
            traceRefByOrigRow[ind.indexInfo.currentIndex_.value()] = NodalRelTraceRef{2, indOldToNew[idx]};
        } else {
            gind.g = 0.0;
            NodalCoupledIndStamp cis{};
            cis.origIndIdx  = static_cast<int32_t>(idx);
            cis.nodalIndIdx = indOldToNew[idx];
            cis.diagCsrIdx  = find_any_csr_idx(gind.curIdx, gind.curIdx);
            cis.diagBaseVal = ind.matrixInfo.nonZeros_.back();
            nodalCoupledIndStamps_.push_back(cis);
            for (const auto& m : ind.get_mutualInductance()) {
                const int32_t mutSlot = static_cast<int32_t>(nodalMuts_.size());
                GpuMut        gmut{};
                gmut.targetIndIdx = indOldToNew[m.first];
                gmut.targetCurIdx = nodalPermToSolver_[inductors_[m.first].indexInfo.currentIndex_.value()];
                gmut.M            = m.second;
                nodalMuts_.push_back(gmut);

                NodalCoupledMutStamp cms{};
                cms.origIndIdx1 = static_cast<int32_t>(idx);
                cms.origIndIdx2 = static_cast<int32_t>(m.first);
                cms.nodalMutIdx = mutSlot;
                cms.csrIdx      = find_any_csr_idx(gind.curIdx, gmut.targetCurIdx);
                cms.baseVal     = (atyp_ == AnalysisType::Voltage) ? (-(3.0 / (2.0 * stepSize_)) * m.second)
                                                                   : (-(m.second / Constants::SIGMA));
                nodalCoupledMutStamps_.push_back(cms);
            }
            gind.mutCount = static_cast<int32_t>(nodalMuts_.size()) - gind.mutStart;
        }
    }

    nodalRLEdges_.clear();
    nodalRLEdges_.reserve(rlEdges.size());
    for (const auto& e : rlEdges) {
        if (!e.active || (e.zR + e.zL) <= 0.0) { continue; }
        NodalRLEdgeStamp es{};
        es.zR0         = e.zR;
        es.zL0         = e.zL;
        es.nzIdxPP     = find_csr_idx(e.posNode, e.posNode);
        es.nzIdxQQ     = find_csr_idx(e.negNode, e.negNode);
        es.nzIdxPQ     = find_csr_idx(e.posNode, e.negNode);
        es.nzIdxQP     = find_csr_idx(e.negNode, e.posNode);
        es.nodalResIdx = (e.resIdx >= 0) ? resOldToNew[e.resIdx] : -1;
        es.nodalIndIdx = (e.indIdx >= 0) ? indOldToNew[e.indIdx] : -1;
        es.origResIdx  = e.resIdx;
        es.origIndIdx  = e.indIdx;
        es.resParts    = e.resParts;
        es.indParts    = e.indParts;
        es.indLParts   = e.indLParts;
        nodalRLEdges_.push_back(std::move(es));
    }

    nodalCaps_.resize(capacitors_.size());
    nodalCapStamps_.resize(capacitors_.size());
    for (size_t idx = 0; idx < capacitors_.size(); ++idx) {
        const auto& cap  = capacitors_[idx];
        GpuCap&     gcap = nodalCaps_[idx];
        const int64_t p  = cap.indexInfo.posIndex_ ? cap.indexInfo.posIndex_.value() : -1;
        const int64_t q  = cap.indexInfo.negIndex_ ? cap.indexInfo.negIndex_.value() : -1;
        gcap.posIdx      = encode_node(cap.indexInfo.posIndex_);
        gcap.negIdx      = encode_node(cap.indexInfo.negIndex_);
        gcap.curIdx      = nodalPermToSolver_[cap.indexInfo.currentIndex_.value()];
        gcap.pn1         = cap.pn1_;
        gcap.pn2         = cap.pn2_;
        gcap.pn3         = cap.pn3_;
        gcap.pn4         = cap.pn4_;
        gcap.g           = -1.0 / cap.matrixInfo.nonZeros_.back();
        nodalCapStamps_[idx] = Nodal2TermStamp{
                gcap.g, find_csr_idx(p, p), find_csr_idx(q, q), find_csr_idx(p, q), find_csr_idx(q, p)};

        GpuRelTrace& tc = traceDescByOrigRow[cap.indexInfo.currentIndex_.value()];
        tc.localAbsIdx  = gcap.curIdx;
        tc.traceType    = 3;
        tc.posIdx       = gcap.posIdx;
        tc.negIdx       = gcap.negIdx;
        tc.gBranch      = gcap.g;
        traceRefByOrigRow[cap.indexInfo.currentIndex_.value()] = NodalRelTraceRef{3, static_cast<int32_t>(idx)};
    }

    nodalVSs_.resize(vsources_.size());
    for (size_t idx = 0; idx < vsources_.size(); ++idx) {
        const auto& vs  = vsources_[idx];
        GpuVS&      gvs = nodalVSs_[idx];
        gvs.posIdx      = encode_node(vs.indexInfo.posIndex_);
        gvs.negIdx      = encode_node(vs.indexInfo.negIndex_);
        gvs.curIdx      = (vsDirichletNode[idx] >= 0) ? nodalPermToSolver_[vsDirichletNode[idx]]
                                                      : nodalPermToSolver_[vs.indexInfo.currentIndex_.value()];
        gvs.srcIdx      = static_cast<int32_t>(vs.sourceIndex_);
        gvs.pn1         = vs.pn1_;
        gvs.pn2         = vs.pn2_;
    }

    nodalPSs_.resize(psources_.size());
    for (size_t idx = 0; idx < psources_.size(); ++idx) {
        const auto& ps  = psources_[idx];
        GpuPS&      gps = nodalPSs_[idx];
        gps.curIdx      = (psDirichletNode[idx] >= 0) ? nodalPermToSolver_[psDirichletNode[idx]]
                                                      : nodalPermToSolver_[ps.indexInfo.currentIndex_.value()];
        gps.srcIdx      = static_cast<int32_t>(ps.sourceIndex_);
    }

    nodalCSs_.resize(mObj.components.currentsources.size());
    for (size_t idx = 0; idx < mObj.components.currentsources.size(); ++idx) {
        const auto& cs  = mObj.components.currentsources[idx];
        GpuCS&      gcs = nodalCSs_[idx];
        gcs.posIdx      = encode_node(cs.indexInfo.posIndex_);
        gcs.negIdx      = encode_node(cs.indexInfo.negIndex_);
        gcs.srcIdx      = static_cast<int32_t>(cs.sourceIndex_);
    }

    nodalCCVSs_.resize(ccvss_.size());
    for (size_t idx = 0; idx < ccvss_.size(); ++idx) {
        const auto& ccvs  = ccvss_[idx];
        GpuCCVS&    gccvs = nodalCCVSs_[idx];
        gccvs.posIdx      = encode_node(ccvs.indexInfo.posIndex_);
        gccvs.negIdx      = encode_node(ccvs.indexInfo.negIndex_);
        gccvs.curIdx      = nodalPermToSolver_[ccvs.indexInfo.currentIndex_.value()];
    }

    nodalVCCSs_.resize(vccss_.size());
    for (size_t idx = 0; idx < vccss_.size(); ++idx) {
        const auto& vccs  = vccss_[idx];
        GpuVCCS&    gvccs = nodalVCCSs_[idx];
        gvccs.posIdx2     = encode_node(vccs.posIndex2_);
        gvccs.negIdx2     = encode_node(vccs.negIndex2_);
        gvccs.curIdx      = nodalPermToSolver_[vccs.indexInfo.currentIndex_.value()];
    }

    nodalTxStamps_.clear();
    nodalTxStamps_.reserve(txlines_.size() * 2);
    for (size_t idx = 0; idx < txlines_.size(); ++idx) {
        const auto&   tx  = txlines_[idx];
        const double  gTx = -1.0 / tx.matrixInfo.nonZeros_.back();
        const int64_t p1n = tx.indexInfo.posIndex_ ? tx.indexInfo.posIndex_.value() : -1;
        const int64_t q1n = tx.indexInfo.negIndex_ ? tx.indexInfo.negIndex_.value() : -1;
        const int64_t p2n = tx.posIndex2_ ? tx.posIndex2_.value() : -1;
        const int64_t q2n = tx.negIndex2_ ? tx.negIndex2_.value() : -1;

        GpuTxHalf p1{};
        p1.txIdx   = static_cast<int32_t>(idx);
        p1.isPort2 = 0;
        p1.posIdx  = encode_node(tx.indexInfo.posIndex_);
        p1.negIdx  = encode_node(tx.indexInfo.negIndex_);
        p1.curIdx  = nodalPermToSolver_[tx.indexInfo.currentIndex_.value()];
        p1.n1      = tx.n1_1_;
        p1.n2      = tx.n2_1_;
        p1.g       = gTx;
        nodalTxHalves_.push_back(p1);
        nodalTxStamps_.push_back(Nodal2TermStamp{
                gTx, find_csr_idx(p1n, p1n), find_csr_idx(q1n, q1n), find_csr_idx(p1n, q1n), find_csr_idx(q1n, p1n)});

        GpuRelTrace& tc1 = traceDescByOrigRow[tx.indexInfo.currentIndex_.value()];
        tc1.localAbsIdx  = p1.curIdx;
        tc1.traceType    = 3;
        tc1.posIdx       = p1.posIdx;
        tc1.negIdx       = p1.negIdx;
        tc1.gBranch      = p1.g;
        traceRefByOrigRow[tx.indexInfo.currentIndex_.value()] = NodalRelTraceRef{4, static_cast<int32_t>(2 * idx)};

        GpuTxHalf p2{};
        p2.txIdx   = static_cast<int32_t>(idx);
        p2.isPort2 = 1;
        p2.posIdx  = encode_node(tx.posIndex2_);
        p2.negIdx  = encode_node(tx.negIndex2_);
        p2.curIdx  = nodalPermToSolver_[tx.currentIndex2_];
        p2.n1      = tx.n1_2_;
        p2.n2      = tx.n2_2_;
        p2.g       = gTx;
        nodalTxHalves_.push_back(p2);
        nodalTxStamps_.push_back(Nodal2TermStamp{
                gTx, find_csr_idx(p2n, p2n), find_csr_idx(q2n, q2n), find_csr_idx(p2n, q2n), find_csr_idx(q2n, p2n)});

        GpuRelTrace& tc2 = traceDescByOrigRow[tx.currentIndex2_];
        tc2.localAbsIdx  = p2.curIdx;
        tc2.traceType    = 3;
        tc2.posIdx       = p2.posIdx;
        tc2.negIdx       = p2.negIdx;
        tc2.gBranch      = p2.g;
        traceRefByOrigRow[tx.currentIndex2_] = NodalRelTraceRef{4, static_cast<int32_t>(2 * idx + 1)};
    }

    if (!mObj.relevantTraces.empty()) {
        if (!gpu_) {
            struct DiffPair {
                int64_t n1         = -1;
                int64_t n2         = -1;
                int32_t count      = 0;
                int64_t foldedInto = -1;
            };
            std::vector<int32_t>  refCount(static_cast<size_t>(N), 0);
            std::vector<DiffPair> diffPairs;
            for (const auto& tr : mObj.relevantTraces) {
                if (tr.index1 && *tr.index1 >= 0 && *tr.index1 < N) { ++refCount[*tr.index1]; }
                if (tr.index2 && *tr.index2 >= 0 && *tr.index2 < N) { ++refCount[*tr.index2]; }
                if (tr.variableIndex && *tr.variableIndex >= 0 && *tr.variableIndex < N) {
                    ++refCount[*tr.variableIndex];
                }
                if (tr.index1 && tr.index2 && !tr.variableIndex) {
                    const int64_t n1 = *tr.index1;
                    const int64_t n2 = *tr.index2;
                    if (n1 >= 0 && n1 < N && n2 >= 0 && n2 < N && n1 != n2) {
                        bool found = false;
                        for (auto& dp : diffPairs) {
                            if (dp.n1 == n1 && dp.n2 == n2) {
                                ++dp.count;
                                found = true;
                                break;
                            }
                        }
                        if (!found) { diffPairs.push_back(DiffPair{n1, n2, 1, -1}); }
                    }
                }
            }

            std::vector<int32_t> origTraceType(static_cast<size_t>(N), 0);
            std::vector<int32_t> origLocalAbsIdx(static_cast<size_t>(N), -1);
            for (int64_t r = 0; r < N; ++r) {
                origTraceType[r]   = traceDescByOrigRow[r].traceType;
                origLocalAbsIdx[r] = traceDescByOrigRow[r].localAbsIdx;
            }

            std::vector<uint8_t> usedAsTarget(static_cast<size_t>(N), 0);
            bool                 anyFolded = false;
            bool                 progress  = true;
            while (progress) {
                progress = false;
                for (auto& dp : diffPairs) {
                    if (dp.foldedInto != -1) { continue; }
                    const int64_t n1 = dp.n1;
                    const int64_t n2 = dp.n2;
                    if (origTraceType[n1] != 0 || origTraceType[n2] != 0) { continue; }
                    const int32_t r1 = origLocalAbsIdx[n1];
                    const int32_t r2 = origLocalAbsIdx[n2];
                    if (r1 < 0 || r1 >= nodalNRed_ || r2 < 0 || r2 >= nodalNRed_) { continue; }
                    if (nodalIsDirichletRed_[r1] || nodalIsDirichletRed_[r2]) { continue; }
                    bool connected = false;
                    for (int64_t k = nodalRp_[r1]; k < nodalRp_[r1 + 1]; ++k) {
                        if (nodalCi_[k] == r2) {
                            connected = true;
                            break;
                        }
                    }
                    if (!connected) { continue; }
                    if (!usedAsTarget[n1] && refCount[n1] == dp.count) {
                        GpuRelTrace& rt1 = traceDescByOrigRow[n1];
                        rt1.traceType    = 4;
                        rt1.posIdx       = r1;
                        rt1.negIdx       = r2;
                        dp.foldedInto    = n1;
                        usedAsTarget[n1] = 1;
                        refCount[n2]    -= dp.count;
                        if (refCount[n2] == 0 && !usedAsTarget[n2]) { results.xVector[n2].reset(); }
                        anyFolded = true;
                        progress  = true;
                    } else if (!usedAsTarget[n2] && refCount[n2] == dp.count) {
                        GpuRelTrace& rt2 = traceDescByOrigRow[n2];
                        rt2.traceType    = 4;
                        rt2.posIdx       = r1;
                        rt2.negIdx       = r2;
                        dp.foldedInto    = n2;
                        usedAsTarget[n2] = 1;
                        refCount[n1]    -= dp.count;
                        if (refCount[n1] == 0 && !usedAsTarget[n1]) { results.xVector[n1].reset(); }
                        anyFolded = true;
                        progress  = true;
                    }
                }
            }
            if (anyFolded) {
                std::vector<int64_t> activeRelIndices;
                activeRelIndices.reserve(mObj.relevantIndices.size());
                for (int64_t r : mObj.relevantIndices) {
                    if (r >= 0 && r < N && refCount[r] == 0 && !usedAsTarget[r]) {
                        results.xVector[r].reset();
                    } else if (r >= 0 && r < N && results.xVector[r].has_value()) {
                        activeRelIndices.push_back(r);
                    }
                }
                mObj.relevantIndices = std::move(activeRelIndices);
                for (auto& tr : mObj.relevantTraces) {
                    if (tr.index1 && tr.index2 && !tr.variableIndex) {
                        const int64_t n1 = *tr.index1;
                        const int64_t n2 = *tr.index2;
                        for (const auto& dp : diffPairs) {
                            if (dp.n1 == n1 && dp.n2 == n2 && dp.foldedInto != -1) {
                                tr.index1 = dp.foldedInto;
                                tr.index2.reset();
                                break;
                            }
                        }
                    }
                }
                init_event_trackers(mObj);
            }
        }
        for (int64_t globR : mObj.relevantIndices) {
            if (globR >= 0 && globR < N) {
                GpuRelTrace grt = traceDescByOrigRow[globR];
                grt.traceSlot   = static_cast<int32_t>(nodalRelTraces_.size());
                nodalRelTraces_.push_back(grt);
                nodalRelTraceRefs_.push_back(traceRefByOrigRow[globR]);
            }
        }
    } else {
        for (int64_t globR = 0; globR < N; ++globR) {
            GpuRelTrace grt = traceDescByOrigRow[globR];
            grt.traceSlot   = static_cast<int32_t>(nodalRelTraces_.size());
            nodalRelTraces_.push_back(grt);
            nodalRelTraceRefs_.push_back(traceRefByOrigRow[globR]);
        }
    }

    return true;
#else
    (void) mObj;
    return false;
#endif
}

void Simulation::save_nodal_checkpoint(RollingCheckpoint& ckpt, int64_t stepIdx) {
#ifndef SLU
    ckpt.valid     = true;
    ckpt.stepIdx   = stepIdx;
    ckpt.subSteps  = subSteps_;
    ckpt.stepSize  = stepSize_;
    ckpt.keptCount = 0;
    if (atyp_ == AnalysisType::Voltage && !nodalInds_.empty()) { ckpt.x = x_; }
    ckpt.b             = b_;
    ckpt.nodalX        = nodalX_;
    ckpt.nodalB        = nodalB_;
    ckpt.nodalNz       = nodalNz_;
    ckpt.nodalJJs      = nodalJJs_;
    ckpt.nodalRess     = nodalRess_;
    ckpt.nodalInds     = nodalInds_;
    ckpt.nodalCaps     = nodalCaps_;
    ckpt.nodalVSs      = nodalVSs_;
    ckpt.nodalCCVSs    = nodalCCVSs_;
    ckpt.nodalVCCSs    = nodalVCCSs_;
    ckpt.nodalTxHalves = nodalTxHalves_;
    ckpt.mnaJJs.resize(jjs_.size());
    for (size_t i = 0; i < jjs_.size(); ++i) { ckpt.mnaJJs[i].state = jjs_[i].state_; }
    size_t totalTxHist = 0;
    for (const auto& tx : txlines_) { totalTxHist += tx.hist_.size(); }
    ckpt.txHistFlat.resize(totalTxHist);
    size_t off = 0;
    for (const auto& tx : txlines_) {
        if (!tx.hist_.empty()) {
            std::copy(tx.hist_.begin(), tx.hist_.end(), ckpt.txHistFlat.begin() + static_cast<std::ptrdiff_t>(off));
            off += tx.hist_.size();
        }
    }
    if (!eventTrackers_.empty()) { ckpt.eventTrackers = eventTrackers_; }
#else
    (void) ckpt;
    (void) stepIdx;
#endif
}

void Simulation::restore_nodal_checkpoint(const RollingCheckpoint& ckpt) {
#ifndef SLU
    if (!ckpt.valid) { return; }
    if (atyp_ == AnalysisType::Voltage && !nodalInds_.empty() && !ckpt.x.empty()) { x_ = ckpt.x; }
    b_             = ckpt.b;
    nodalX_        = ckpt.nodalX;
    nodalB_        = ckpt.nodalB;
    nodalNz_       = ckpt.nodalNz;
    nodalJJs_      = ckpt.nodalJJs;
    nodalRess_     = ckpt.nodalRess;
    nodalInds_     = ckpt.nodalInds;
    nodalCaps_     = ckpt.nodalCaps;
    nodalVSs_      = ckpt.nodalVSs;
    nodalCCVSs_    = ckpt.nodalCCVSs;
    nodalVCCSs_    = ckpt.nodalVCCSs;
    nodalTxHalves_ = ckpt.nodalTxHalves;
    for (size_t i = 0; i < jjs_.size(); ++i) {
        jjs_[i].state_                     = ckpt.mnaJJs[i].state;
        jjs_[i].it_                        = nodalJJs_[i].it;
        jjs_[i].matrixInfo.nonZeros_.back() = nodalJJs_[i].curNzVal;
    }
    size_t off = 0;
    for (auto& tx : txlines_) {
        if (!tx.hist_.empty()) {
            std::copy(ckpt.txHistFlat.begin() + static_cast<std::ptrdiff_t>(off),
                      ckpt.txHistFlat.begin() + static_cast<std::ptrdiff_t>(off + tx.hist_.size()),
                      tx.hist_.begin());
            off += tx.hist_.size();
        }
    }
    if (!eventTrackers_.empty()) { eventTrackers_ = ckpt.eventTrackers; }
    subSteps_ = ckpt.subSteps;
    stepSize_ = ckpt.stepSize;
#else
    (void) ckpt;
#endif
}

void Simulation::rescale_nodal_timestep(double oldH, double newH, bool hasPrevStep) {
#ifndef SLU
    const double r     = newH / oldH;
    const double rBase = newH / baseStepSize_;
    stepSize_          = newH;

    auto read_nx = [&](int32_t idx) -> double {
        if (idx >= 0) { return nodalX_[idx]; }
        if (idx <= -2) { return nodalX_[-idx - 2]; }
        return 0.0;
    };
    auto interp_quad = [](double y0, double y1, double y2, double tau) -> double {
        const double d1 = y1 - y0;
        const double d2 = y2 - 2.0 * y1 + y0;
        return y0 + tau * d1 + 0.5 * tau * (tau - 1.0) * d2;
    };

    if (hasPrevStep && std::abs(r - 1.0) > 1e-15) {
        for (size_t jIdx = 0; jIdx < nodalJJs_.size(); ++jIdx) {
            GpuJJ&       gj    = nodalJJs_[jIdx];
            const double vDiff = read_nx(gj.posIdx) - read_nx(gj.negIdx);
            double       pn1P  = vDiff;
            double       vn1P  = gj.vn1;
            if (atyp_ == AnalysisType::Voltage) {
                vn1P = vDiff;
                pn1P = gj.gVar * (vDiff - b_[gj.varIdx]);
            } else {
                vn1P = gj.gVar * (vDiff - b_[gj.varIdx]);
            }
            const double oldPn2 = gj.pn2;
            gj.pn2              = (1.0 - r) * pn1P + r * oldPn2;
            gj.pn3              = (1.0 - 2.0 * r) * pn1P + 2.0 * r * oldPn2;
            gj.pn4              = (1.0 - 3.0 * r) * pn1P + 3.0 * r * oldPn2;

            const double oldVn2 = gj.vn2;
            const double oldVn3 = gj.vn3;
            gj.vn2              = (1.0 - r) * vn1P + r * oldVn2;
            gj.vn3              = interp_quad(vn1P, oldVn2, oldVn3, 2.0 * r);
            gj.vn4              = interp_quad(vn1P, oldVn2, oldVn3, 3.0 * r);
        }
        if (atyp_ == AnalysisType::Phase) {
            for (size_t rIdx = 0; rIdx < nodalRess_.size(); ++rIdx) {
                GpuRes&      gr    = nodalRess_[rIdx];
                const double vDiff = read_nx(gr.posIdx) - read_nx(gr.negIdx);
                const double pn1P  = gr.alpha * vDiff + (1.0 - gr.alpha) * gr.pn1;
                gr.pn2             = (1.0 - r) * pn1P + r * gr.pn2;
                gr.pn1             = pn1P;
            }
        }
        if (atyp_ == AnalysisType::Voltage) {
            for (size_t lIdx = 0; lIdx < nodalInds_.size(); ++lIdx) {
                GpuInd&      gi     = nodalInds_[lIdx];
                const double iPrev  = (gi.g > 0.0) ? x_[gi.curIdx] : nodalX_[gi.curIdx];
                const double oldIn2 = gi.In2;
                gi.In2              = (1.0 - r) * iPrev + r * oldIn2;
                gi.In3              = (1.0 - 2.0 * r) * iPrev + 2.0 * r * oldIn2;
                gi.In4              = (1.0 - 3.0 * r) * iPrev + 3.0 * r * oldIn2;
            }
        }
        for (size_t cIdx = 0; cIdx < nodalCaps_.size(); ++cIdx) {
            GpuCap&      gc   = nodalCaps_[cIdx];
            const double pn1P = read_nx(gc.posIdx) - read_nx(gc.negIdx);
            if (atyp_ == AnalysisType::Voltage) {
                gc.pn2 = (1.0 - r) * pn1P + r * gc.pn2;
            } else {
                const double oldPn2 = gc.pn2;
                const double oldPn3 = gc.pn3;
                gc.pn2              = interp_quad(pn1P, oldPn2, oldPn3, r);
                gc.pn3              = interp_quad(pn1P, oldPn2, oldPn3, 2.0 * r);
                gc.pn4              = interp_quad(pn1P, oldPn2, oldPn3, 3.0 * r);
            }
        }
        if (atyp_ == AnalysisType::Phase) {
            for (auto& vs : nodalVSs_) {
                const double pn1P = read_nx(vs.posIdx) - read_nx(vs.negIdx);
                vs.pn2            = (1.0 - r) * pn1P + r * vs.pn2;
            }
            for (auto& cc : nodalCCVSs_) {
                const double pn1P = read_nx(cc.posIdx) - read_nx(cc.negIdx);
                cc.pn2            = (1.0 - r) * pn1P + r * cc.pn2;
            }
            for (auto& vc : nodalVCCSs_) {
                const double pn1P = read_nx(vc.posIdx2) - read_nx(vc.negIdx2);
                vc.pn2            = (1.0 - r) * pn1P + r * vc.pn2;
            }
            for (auto& th : nodalTxHalves_) { th.n2 = (1.0 - r) * th.n1 + r * th.n2; }
        }
    }

    std::copy(nodalFixedNz_.begin(), nodalFixedNz_.end(), nodalNz_.begin());
    for (const auto& kv : nodalScaleH_) { nodalNz_[kv.first] += kv.second * rBase; }
    for (const auto& kv : nodalScaleInvH_) { nodalNz_[kv.first] += kv.second / rBase; }

    auto add_stamp = [&](int32_t pp, int32_t qq, int32_t pq, int32_t qp, double g) {
        if (pp >= 0) { nodalNz_[pp] += g; }
        if (qq >= 0) { nodalNz_[qq] += g; }
        if (pq >= 0) { nodalNz_[pq] -= g; }
        if (qp >= 0) { nodalNz_[qp] -= g; }
    };

    for (size_t jIdx = 0; jIdx < nodalJJs_.size(); ++jIdx) {
        JJ&          jj        = jjs_[jIdx];
        GpuJJ&       gj        = nodalJJs_[jIdx];
        const double vDiff     = read_nx(gj.posIdx) - read_nx(gj.negIdx);
        const double oldVarVal = hasPrevStep ? (gj.gVar * (vDiff - b_[gj.varIdx])) : 0.0;
        jj.h_                  = newH;
        // The same Josephson scale as JJ's constructor and the phase-history RHS (upstream 69b9f1d, #91).
        jj.phaseConst_         = (atyp_ == AnalysisType::Voltage) ? ((3.0 * Constants::SIGMA) / (2.0 * newH))
                                                                  : ((2.0 * newH) / (3.0 * Constants::SIGMA));
        jj.negInvSubgap_       = -1.0 / jj.subgap_impedance();
        jj.negInvTrans_        = -1.0 / jj.transient_impedance();
        jj.negInvNormal_       = -1.0 / jj.normal_impedance();
        jj.matrixInfo.nonZeros_.back()
                = (jj.state_ == 0) ? jj.negInvSubgap_ : ((jj.state_ == 1) ? jj.negInvTrans_ : jj.negInvNormal_);
        gj.gVar         = 1.0 / jj.phaseConst_;
        gj.gScale       = (atyp_ == AnalysisType::Phase) ? gj.gVar : 1.0;
        gj.negInvSubgap = jj.negInvSubgap_;
        gj.negInvTrans  = jj.negInvTrans_;
        gj.negInvNormal = jj.negInvNormal_;
        gj.curNzVal     = jj.matrixInfo.nonZeros_.back();
        if (hasPrevStep) { b_[gj.varIdx] = vDiff - oldVarVal / gj.gVar; }
        add_stamp(gj.nzIdxPP, gj.nzIdxQQ, gj.nzIdxPQ, gj.nzIdxQP, gj.gScale * (-1.0 / gj.curNzVal));
    }

    for (const auto& es : nodalRLEdges_) {
        const double zR   = (atyp_ == AnalysisType::Phase) ? (es.zR0 * rBase) : es.zR0;
        const double zL   = (atyp_ == AnalysisType::Voltage) ? (es.zL0 / rBase) : es.zL0;
        const double zTot = zR + zL;
        const double gEff = 1.0 / zTot;
        add_stamp(es.nzIdxPP, es.nzIdxQQ, es.nzIdxPQ, es.nzIdxQP, gEff);
        if (es.nodalResIdx >= 0) {
            GpuRes&      gr       = nodalRess_[es.nodalResIdx];
            const double newAlpha = zR / zTot;
            if (hasPrevStep && std::abs(r - 1.0) > 1e-15 && atyp_ == AnalysisType::Phase) {
                const double vDiff = read_nx(gr.posIdx) - read_nx(gr.negIdx);
                const double pn1P  = gr.pn1;
                gr.pn1             = (1.0 - newAlpha > 1e-15) ? ((pn1P - newAlpha * vDiff) / (1.0 - newAlpha)) : pn1P;
            }
            gr.g     = gEff;
            gr.alpha = newAlpha;
        }
        if (es.nodalIndIdx >= 0) { nodalInds_[es.nodalIndIdx].g = gEff; }
    }

    for (size_t cIdx = 0; cIdx < nodalCaps_.size(); ++cIdx) {
        const auto&  cs   = nodalCapStamps_[cIdx];
        const double gCap = (atyp_ == AnalysisType::Voltage) ? (cs.g0 / rBase) : (cs.g0 / (rBase * rBase));
        nodalCaps_[cIdx].g = gCap;
        add_stamp(cs.nzIdxPP, cs.nzIdxQQ, cs.nzIdxPQ, cs.nzIdxQP, gCap);
    }

    for (size_t thIdx = 0; thIdx < nodalTxHalves_.size(); ++thIdx) {
        const auto&  ts  = nodalTxStamps_[thIdx];
        const double gTx = (atyp_ == AnalysisType::Voltage) ? ts.g0 : (ts.g0 / rBase);
        nodalTxHalves_[thIdx].g = gTx;
        add_stamp(ts.nzIdxPP, ts.nzIdxQQ, ts.nzIdxPQ, ts.nzIdxQP, gTx);
    }

    for (size_t tIdx = 0; tIdx < nodalRelTraces_.size(); ++tIdx) {
        GpuRelTrace& tr = nodalRelTraces_[tIdx];
        if (tr.traceType == 1) {
            tr.gBranch = nodalJJs_[tr.jjIdx].gVar;
        } else if (tr.traceType == 2) {
            tr.gBranch = nodalJJs_[tr.jjIdx].gScale;
        } else if (tr.traceType == 3 && tIdx < nodalRelTraceRefs_.size()) {
            const auto& ref = nodalRelTraceRefs_[tIdx];
            if (ref.devKind == 1 && ref.devIdx >= 0) {
                tr.gBranch = nodalRess_[ref.devIdx].g;
            } else if (ref.devKind == 2 && ref.devIdx >= 0) {
                tr.gBranch = nodalInds_[ref.devIdx].g;
            } else if (ref.devKind == 3 && ref.devIdx >= 0) {
                tr.gBranch = nodalCaps_[ref.devIdx].g;
            } else if (ref.devKind == 4 && ref.devIdx >= 0) {
                tr.gBranch = nodalTxHalves_[ref.devIdx].g;
            }
        }
    }

    if (SymbolicRed_ && NumericRed_) {
        int64_t ok = klu_l_refactor(
                nodalRp_.data(), nodalCi_.data(), nodalNz_.data(), SymbolicRed_, NumericRed_, &CommonRed_);
        if (!ok) {
            klu_l_free_numeric(&NumericRed_, &CommonRed_);
            NumericRed_ = klu_l_factor(
                    nodalRp_.data(), nodalCi_.data(), nodalNz_.data(), SymbolicRed_, &CommonRed_);
        }
    }
#else
    (void) oldH;
    (void) newH;
    (void) hasPrevStep;
#endif
}

// Every waveform that draws noise, in a fixed order (rollback checkpoints).
template <typename Fn> void Simulation::for_each_noise(Matrix& mObj, Fn&& fn) {
    for (auto& src : mObj.sourcegen) {
        if (src.stateful()) { fn(src); }
    }
    for (auto& jj : jjs_) {
        if (jj.thermalNoise) { fn(jj.thermalNoise.value()); }
        if (jj.icNoise) { fn(jj.icNoise.value()); }
    }
    for (auto& res : resistors_) {
        if (res.thermalNoise) { fn(res.thermalNoise.value()); }
    }
}

void Simulation::save_mna_checkpoint(RollingCheckpoint& ckpt, int64_t stepIdx) {
    ckpt.valid     = true;
    ckpt.stepIdx   = stepIdx;
    ckpt.subSteps  = subSteps_;
    ckpt.stepSize  = stepSize_;
    ckpt.keptCount = results.timeAxis.size();
    ckpt.x         = x_;
    if (!cosimMode_) { ckpt.b = b_; }
    ckpt.mnaJJs.resize(jjs_.size());
    for (size_t i = 0; i < jjs_.size(); ++i) {
        const auto& jj = jjs_[i];
        ckpt.mnaJJs[i] = MnaJJState{jj.state_,
                                    jj.pn1_,
                                    jj.pn2_,
                                    jj.pn3_,
                                    jj.pn4_,
                                    jj.phi0_,
                                    jj.vn1_,
                                    jj.vn2_,
                                    jj.vn3_,
                                    jj.vn4_,
                                    jj.vn5_,
                                    jj.vn6_,
                                    jj.it_,
                                    jj.cTerm_,
                                    jj.matrixInfo.nonZeros_.back()};
    }
    if (atyp_ == AnalysisType::Phase) {
        ckpt.mnaRess.resize(resistors_.size());
        for (size_t i = 0; i < resistors_.size(); ++i) {
            const auto& r   = resistors_[i];
            ckpt.mnaRess[i] = MnaP4State{r.pn1_, r.pn2_, r.pn3_, r.pn4_};
        }
    }
    if (atyp_ == AnalysisType::Voltage) {
        ckpt.mnaInds.resize(inductors_.size());
        for (size_t i = 0; i < inductors_.size(); ++i) {
            const auto& ind = inductors_[i];
            ckpt.mnaInds[i] = MnaIndState{ind.In2_, ind.In3_, ind.In4_};
        }
    }
    ckpt.mnaCaps.resize(capacitors_.size());
    for (size_t i = 0; i < capacitors_.size(); ++i) {
        const auto& c   = capacitors_[i];
        ckpt.mnaCaps[i] = MnaCapState{c.pn1_, c.pn2_, c.pn3_, c.pn4_, c.pn5_, c.pn6_, c.pn7_};
    }
    ckpt.mnaVSs.resize(vsources_.size());
    for (size_t i = 0; i < vsources_.size(); ++i) {
        const auto& v  = vsources_[i];
        ckpt.mnaVSs[i] = MnaP4State{v.pn1_, v.pn2_, v.pn3_, v.pn4_};
    }
    ckpt.mnaCCVSs.resize(ccvss_.size());
    for (size_t i = 0; i < ccvss_.size(); ++i) {
        const auto& c    = ccvss_[i];
        ckpt.mnaCCVSs[i] = MnaP4State{c.pn1_, c.pn2_, c.pn3_, c.pn4_};
    }
    ckpt.mnaVCCSs.resize(vccss_.size());
    for (size_t i = 0; i < vccss_.size(); ++i) {
        const auto& v    = vccss_[i];
        ckpt.mnaVCCSs[i] = MnaP4State{v.pn1_, v.pn2_, v.pn3_, v.pn4_};
    }
    ckpt.mnaNanowires.resize(nanowires_.size());
    for (size_t i = 0; i < nanowires_.size(); ++i) {
        const auto& nw       = nanowires_[i];
        ckpt.mnaNanowires[i] = MnaNanowireState{nw.state_,
                                                nw.w_,
                                                nw.rCh_,
                                                nw.phiRn1_,
                                                nw.phiRn2_,
                                                nw.prevRhs_,
                                                nw.In2_,
                                                nw.In3_,
                                                nw.In4_,
                                                nw.matrixInfo.nonZeros_.back()};
    }
    ckpt.txScalars.resize(txlines_.size());
    size_t totalTxHist = 0;
    for (size_t i = 0; i < txlines_.size(); ++i) {
        const auto& tx     = txlines_[i];
        ckpt.txScalars[i]  = TxScalarState{
                tx.n1_1_, tx.n2_1_, tx.n1_2_, tx.n2_2_, tx.nk_1_, tx.nk_2_, tx.nk1_1_, tx.nk1_2_, tx.nk2_1_, tx.nk2_2_};
        totalTxHist += tx.hist_.size();
    }
    ckpt.txHistFlat.resize(totalTxHist);
    size_t off = 0;
    for (const auto& tx : txlines_) {
        if (!tx.hist_.empty()) {
            std::copy(tx.hist_.begin(), tx.hist_.end(), ckpt.txHistFlat.begin() + static_cast<std::ptrdiff_t>(off));
            off += tx.hist_.size();
        }
    }
    if (!eventTrackers_.empty()) { ckpt.eventTrackers = eventTrackers_; }
    ckpt.gateHist.clear();
    if (jjScaled_) {
        for (const auto& jj : jjs_) {
            ckpt.gateHist.push_back(jj.gatePn1_);
            ckpt.gateHist.push_back(jj.gatePn2_);
        }
    }
    ckpt.psHist.clear();
    for (const auto& ps : psources_) {
        ckpt.psHist.push_back(ps.pn1_);
        ckpt.psHist.push_back(ps.pn2_);
    }
    ckpt.nlFlux.clear();
    for (auto k : nonlinearInductors_) { ckpt.nlFlux.push_back(inductors_[k].previousFlux_); }
    // Noise generators and the noise stream: a rolled-back interval redraws the same noise.
    ckpt.hasNoise = hasNoiseState_ && matrix_ != nullptr;
    if (ckpt.hasNoise) {
        Rng::save_noise(ckpt.noiseStream);
        size_t n = 0;
        for_each_noise(*matrix_, [&](Function& fn) {
            if (ckpt.noiseFns.size() <= n) { ckpt.noiseFns.emplace_back(); }
            fn.save_noise(ckpt.noiseFns[n++]);
        });
        ckpt.noiseFns.resize(n);
    }
}

void Simulation::restore_mna_checkpoint(Matrix& mObj, const RollingCheckpoint& ckpt) {
    if (!ckpt.valid) { return; }
    needsLU_ = false;
    x_       = ckpt.x;
    if (!cosimMode_ && !ckpt.b.empty()) { b_ = ckpt.b; }
    for (size_t i = 0; i < jjs_.size(); ++i) {
        auto&       jj                      = jjs_[i];
        const auto& s                       = ckpt.mnaJJs[i];
        jj.state_                           = s.state;
        jj.pn1_                             = s.pn1;
        jj.pn2_                             = s.pn2;
        jj.pn3_                             = s.pn3;
        jj.pn4_                             = s.pn4;
        jj.phi0_                            = s.phi0;
        jj.vn1_                             = s.vn1;
        jj.vn2_                             = s.vn2;
        jj.vn3_                             = s.vn3;
        jj.vn4_                             = s.vn4;
        jj.vn5_                             = s.vn5;
        jj.vn6_                             = s.vn6;
        jj.it_                              = s.it;
        jj.cTerm_                           = s.cTerm;
        jj.matrixInfo.nonZeros_.back()      = s.curNzBack;
        if (mObj.nz[jj.nzBackIndex_] != s.curNzBack) {
            mObj.nz[jj.nzBackIndex_] = s.curNzBack;
            needsLU_                 = true;
#ifndef SLU
            if (usePartitions_ && i < jjPartIdx_.size() && i < jjPartNzIdx_.size()) {
                const int64_t p = jjPartIdx_[i];
                if (p >= 0 && p < static_cast<int64_t>(partitions_.size()) && jjPartNzIdx_[i] >= 0) {
                    partitions_[p].nz[jjPartNzIdx_[i]] = s.curNzBack;
                    partitions_[p].needsLU             = true;
                }
            }
#endif
        }
    }
    if (atyp_ == AnalysisType::Phase && ckpt.mnaRess.size() == resistors_.size()) {
        for (size_t i = 0; i < resistors_.size(); ++i) {
            auto&       r = resistors_[i];
            const auto& s = ckpt.mnaRess[i];
            r.pn1_ = s.pn1; r.pn2_ = s.pn2; r.pn3_ = s.pn3; r.pn4_ = s.pn4;
        }
    }
    if (atyp_ == AnalysisType::Voltage && ckpt.mnaInds.size() == inductors_.size()) {
        for (size_t i = 0; i < inductors_.size(); ++i) {
            auto&       ind = inductors_[i];
            const auto& s   = ckpt.mnaInds[i];
            ind.In2_ = s.In2; ind.In3_ = s.In3; ind.In4_ = s.In4;
        }
    }
    for (size_t i = 0; i < capacitors_.size(); ++i) {
        auto&       c  = capacitors_[i];
        const auto& s  = ckpt.mnaCaps[i];
        c.pn1_ = s.pn1; c.pn2_ = s.pn2; c.pn3_ = s.pn3; c.pn4_ = s.pn4;
        c.pn5_ = s.pn5; c.pn6_ = s.pn6; c.pn7_ = s.pn7;
    }
    for (size_t i = 0; i < vsources_.size(); ++i) {
        auto&       v  = vsources_[i];
        const auto& s  = ckpt.mnaVSs[i];
        v.pn1_ = s.pn1; v.pn2_ = s.pn2; v.pn3_ = s.pn3; v.pn4_ = s.pn4;
    }
    for (size_t i = 0; i < ccvss_.size(); ++i) {
        auto&       c  = ccvss_[i];
        const auto& s  = ckpt.mnaCCVSs[i];
        c.pn1_ = s.pn1; c.pn2_ = s.pn2; c.pn3_ = s.pn3; c.pn4_ = s.pn4;
    }
    for (size_t i = 0; i < vccss_.size(); ++i) {
        auto&       v  = vccss_[i];
        const auto& s  = ckpt.mnaVCCSs[i];
        v.pn1_ = s.pn1; v.pn2_ = s.pn2; v.pn3_ = s.pn3; v.pn4_ = s.pn4;
    }
    for (size_t i = 0; i < nanowires_.size(); ++i) {
        auto&       nw                 = nanowires_[i];
        const auto& s                  = ckpt.mnaNanowires[i];
        nw.state_                      = s.state;
        nw.w_                          = s.w;
        nw.rCh_                        = s.rCh;
        nw.phiRn1_                     = s.phiRn1;
        nw.phiRn2_                     = s.phiRn2;
        nw.prevRhs_                    = s.prevRhs;
        nw.In2_                        = s.In2;
        nw.In3_                        = s.In3;
        nw.In4_                        = s.In4;
        nw.matrixInfo.nonZeros_.back() = s.curNzBack;
        if (mObj.nz[nw.nzBackIndex_] != s.curNzBack) {
            mObj.nz[nw.nzBackIndex_] = s.curNzBack;
            needsLU_                 = true;
        }
    }
    size_t off = 0;
    for (size_t i = 0; i < txlines_.size(); ++i) {
        auto&       tx = txlines_[i];
        const auto& s  = ckpt.txScalars[i];
        tx.n1_1_ = s.n1_1; tx.n2_1_ = s.n2_1; tx.n1_2_ = s.n1_2; tx.n2_2_ = s.n2_2;
        tx.nk_1_ = s.nk_1; tx.nk_2_ = s.nk_2; tx.nk1_1_ = s.nk1_1; tx.nk1_2_ = s.nk1_2;
        tx.nk2_1_ = s.nk2_1; tx.nk2_2_ = s.nk2_2;
        if (!tx.hist_.empty()) {
            std::copy(ckpt.txHistFlat.begin() + static_cast<std::ptrdiff_t>(off),
                      ckpt.txHistFlat.begin() + static_cast<std::ptrdiff_t>(off + tx.hist_.size()),
                      tx.hist_.begin());
            off += tx.hist_.size();
        }
    }
    if (results.timeAxis.size() > ckpt.keptCount) {
        results.timeAxis.resize(ckpt.keptCount);
        if (!mObj.relevantTraces.empty()) {
            for (const auto& j : mObj.relevantIndices) {
                if (results.xVector[j] && results.xVector[j]->size() > ckpt.keptCount) {
                    results.xVector[j]->resize(ckpt.keptCount);
                }
            }
        } else {
            for (auto& vecOpt : results.xVector) {
                if (vecOpt && vecOpt->size() > ckpt.keptCount) { vecOpt->resize(ckpt.keptCount); }
            }
        }
        for (auto& vecOpt : results.sourceCurrents) {
            if (vecOpt && vecOpt->size() > ckpt.keptCount) { vecOpt->resize(ckpt.keptCount); }
        }
    }
    if (!eventTrackers_.empty()) { eventTrackers_ = ckpt.eventTrackers; }
    if (ckpt.gateHist.size() == 2 * jjs_.size()) {
        for (size_t i = 0; i < jjs_.size(); ++i) {
            jjs_[i].gatePn1_ = ckpt.gateHist[2 * i];
            jjs_[i].gatePn2_ = ckpt.gateHist[2 * i + 1];
        }
    }
    if (ckpt.psHist.size() == 2 * psources_.size()) {
        for (size_t i = 0; i < psources_.size(); ++i) {
            psources_[i].pn1_ = ckpt.psHist[2 * i];
            psources_[i].pn2_ = ckpt.psHist[2 * i + 1];
        }
    }
    if (ckpt.nlFlux.size() == nonlinearInductors_.size()) {
        for (size_t j = 0; j < nonlinearInductors_.size(); ++j) {
            inductors_[nonlinearInductors_[j]].previousFlux_ = ckpt.nlFlux[j];
        }
    }
    if (ckpt.hasNoise) {
        Rng::restore_noise(ckpt.noiseStream);
        size_t n = 0;
        for_each_noise(mObj, [&](Function& fn) {
            if (n < ckpt.noiseFns.size()) { fn.restore_noise(ckpt.noiseFns[n]); }
            ++n;
        });
    }
    if (stepSize_ != ckpt.stepSize) { rescale_mna_timestep(mObj, stepSize_, ckpt.stepSize, false); }
    subSteps_ = ckpt.subSteps;
    stepSize_ = ckpt.stepSize;
}

void Simulation::rescale_mna_timestep(Matrix& mObj, double oldH, double newH, bool hasPrevStep) {
    const double r = newH / oldH;
    stepSize_      = newH;

    auto read_node_diff = [&](const IndexInfo& info) -> double {
        if (info.posIndex_ && !info.negIndex_) { return x_[info.posIndex_.value()]; }
        if (!info.posIndex_ && info.negIndex_) { return -x_[info.negIndex_.value()]; }
        if (info.posIndex_ && info.negIndex_) { return x_[info.posIndex_.value()] - x_[info.negIndex_.value()]; }
        return 0.0;
    };
    auto interp_quad = [](double y0, double y1, double y2, double tau) -> double {
        const double d1 = y1 - y0;
        const double d2 = y2 - 2.0 * y1 + y0;
        return y0 + tau * d1 + 0.5 * tau * (tau - 1.0) * d2;
    };

    if (hasPrevStep && std::abs(r - 1.0) > 1e-15) {
        for (auto& jj : jjs_) {
            const double nodeDiff = read_node_diff(jj.indexInfo);
            const double pn1P     = (atyp_ == AnalysisType::Voltage) ? x_[jj.variableIndex_] : nodeDiff;
            const double vn1P     = (atyp_ == AnalysisType::Voltage) ? nodeDiff : x_[jj.variableIndex_];
            const double oldPn2   = jj.pn2_;
            jj.pn2_               = (1.0 - r) * pn1P + r * oldPn2;
            jj.pn3_               = (1.0 - 2.0 * r) * pn1P + 2.0 * r * oldPn2;
            jj.pn4_               = (1.0 - 3.0 * r) * pn1P + 3.0 * r * oldPn2;
            const double oldVn2   = jj.vn2_;
            const double oldVn3   = jj.vn3_;
            jj.vn2_               = (1.0 - r) * vn1P + r * oldVn2;
            jj.vn3_               = interp_quad(vn1P, oldVn2, oldVn3, 2.0 * r);
            jj.vn4_               = interp_quad(vn1P, oldVn2, oldVn3, 3.0 * r);
        }
        if (atyp_ == AnalysisType::Phase) {
            for (auto& res : resistors_) {
                const double pn1P = read_node_diff(res.indexInfo);
                res.pn2_          = (1.0 - r) * pn1P + r * res.pn2_;
            }
            for (auto& vs : vsources_) {
                const double pn1P = read_node_diff(vs.indexInfo);
                vs.pn2_           = (1.0 - r) * pn1P + r * vs.pn2_;
            }
            for (auto& cc : ccvss_) {
                const double pn1P = read_node_diff(cc.indexInfo);
                cc.pn2_           = (1.0 - r) * pn1P + r * cc.pn2_;
            }
            for (auto& vc : vccss_) {
                double pn1P = 0.0;
                if (vc.posIndex2_ && !vc.negIndex2_) {
                    pn1P = x_[vc.posIndex2_.value()];
                } else if (!vc.posIndex2_ && vc.negIndex2_) {
                    pn1P = -x_[vc.negIndex2_.value()];
                } else if (vc.posIndex2_ && vc.negIndex2_) {
                    pn1P = x_[vc.posIndex2_.value()] - x_[vc.negIndex2_.value()];
                }
                vc.pn2_ = (1.0 - r) * pn1P + r * vc.pn2_;
            }
            for (auto& tx : txlines_) {
                const double v1P = read_node_diff(tx.indexInfo);
                double       v2P = 0.0;
                if (tx.posIndex2_ && !tx.negIndex2_) {
                    v2P = x_[tx.posIndex2_.value()];
                } else if (!tx.posIndex2_ && tx.negIndex2_) {
                    v2P = -x_[tx.negIndex2_.value()];
                } else if (tx.posIndex2_ && tx.negIndex2_) {
                    v2P = x_[tx.posIndex2_.value()] - x_[tx.negIndex2_.value()];
                }
                tx.n1_1_ = (1.0 - r) * v1P + r * tx.n1_1_;
                tx.n1_2_ = (1.0 - r) * v2P + r * tx.n1_2_;
            }
            for (auto& nw : nanowires_) {
                const double iCh    = x_[nw.indexInfo.currentIndex_.value()];
                const double phiRn1 = nw.prevRhs_ + ((2.0 * oldH) / (3.0 * Constants::SIGMA)) * nw.rCh_ * iCh;
                nw.phiRn1_          = (1.0 - r) * phiRn1 + r * nw.phiRn1_;
                nw.prevRhs_         = phiRn1 - ((2.0 * newH) / (3.0 * Constants::SIGMA)) * nw.rCh_ * iCh;
            }
        }
        if (atyp_ == AnalysisType::Voltage) {
            for (auto& ind : inductors_) {
                const double iPrev  = x_[ind.indexInfo.currentIndex_.value()];
                const double oldIn2 = ind.In2_;
                ind.In2_            = (1.0 - r) * iPrev + r * oldIn2;
                ind.In3_            = (1.0 - 2.0 * r) * iPrev + 2.0 * r * oldIn2;
                ind.In4_            = (1.0 - 3.0 * r) * iPrev + 3.0 * r * oldIn2;
            }
            for (auto& nw : nanowires_) {
                const double iPrev  = x_[nw.indexInfo.currentIndex_.value()];
                const double oldIn2 = nw.In2_;
                nw.In2_             = (1.0 - r) * iPrev + r * oldIn2;
                nw.In3_             = (1.0 - 2.0 * r) * iPrev + 2.0 * r * oldIn2;
                nw.In4_             = (1.0 - 3.0 * r) * iPrev + 3.0 * r * oldIn2;
            }
        }
        for (auto& jj : jjs_) {
            if (!jj.gateIndex_ || atyp_ != AnalysisType::Phase) { continue; }
            const double g0 = x_[jj.gateIndex_.value()];
            const double g1 = jj.gatePn1_, g2 = jj.gatePn2_;
            jj.gatePn1_     = interp_quad(g0, g1, g2, r);
            jj.gatePn2_     = interp_quad(g0, g1, g2, 2.0 * r);
        }
        for (size_t p = 0; p < psources_.size(); ++p) {
            auto& ps = psources_[p];
            if (!mObj.sourcegen[ps.sourceIndex_].stateful() && !capacitorIC_) { continue; }
            ps.pn2_ = (1.0 - r) * ps.pn1_ + r * ps.pn2_;
        }
        for (auto k : nonlinearInductors_) {
            auto&  ind       = inductors_[k];
            double totalFlux = ind.flux(x_[ind.indexInfo.currentIndex_.value()]);
            for (const auto& m : ind.get_mutualInductance()) {
                totalFlux += m.second * x_[inductors_[m.first].indexInfo.currentIndex_.value()];
            }
            ind.previousFlux_ = (1.0 - r) * totalFlux + r * ind.previousFlux_;
        }
        for (auto& cap : capacitors_) {
            const double pn1P = read_node_diff(cap.indexInfo);
            if (atyp_ == AnalysisType::Voltage) {
                cap.pn2_ = (1.0 - r) * pn1P + r * cap.pn2_;
            } else {
                const double oldPn2 = cap.pn2_;
                const double oldPn3 = cap.pn3_;
                cap.pn2_            = interp_quad(pn1P, oldPn2, oldPn3, r);
                cap.pn3_            = interp_quad(pn1P, oldPn2, oldPn3, 2.0 * r);
                cap.pn4_            = interp_quad(pn1P, oldPn2, oldPn3, 3.0 * r);
            }
        }
    }

    const int64_t nNodes = static_cast<int64_t>(mObj.nm.size());
    for (auto& jj : jjs_) {
        jj.h_          = newH;
        // The same Josephson scale as JJ's constructor and the phase-history RHS (upstream 69b9f1d, #91).
        jj.phaseConst_ = (atyp_ == AnalysisType::Voltage) ? ((3.0 * Constants::SIGMA) / (2.0 * newH))
                                                          : ((2.0 * newH) / (3.0 * Constants::SIGMA));
        jj.negInvSubgap_ = -1.0 / jj.subgap_impedance();
        jj.negInvTrans_  = -1.0 / jj.transient_impedance();
        jj.negInvNormal_ = -1.0 / jj.normal_impedance();
        jj.matrixInfo.nonZeros_[jj.hDepPos_] = -jj.phaseConst_;
        jj.matrixInfo.nonZeros_.back()
                = (jj.state_ == 0) ? jj.negInvSubgap_ : ((jj.state_ == 1) ? jj.negInvTrans_ : jj.negInvNormal_);
        mObj.nz[mObj.rp[jj.variableIndex_ + 1] - 1] = -jj.phaseConst_;
        mObj.nz[jj.nzBackIndex_]                    = jj.matrixInfo.nonZeros_.back();
    }
    if (atyp_ == AnalysisType::Phase) {
        for (auto& res : resistors_) {
            res.matrixInfo.nonZeros_.back() *= r;
            mObj.nz[mObj.rp[res.indexInfo.currentIndex_.value() + 1] - 1] = res.matrixInfo.nonZeros_.back();
        }
        for (auto& tx : txlines_) {
            tx.matrixInfo.nonZeros_[tx.hDepPos_] *= r;
            tx.matrixInfo.nonZeros_.back()       *= r;
            mObj.nz[mObj.rp[tx.indexInfo.currentIndex_.value() + 1] - 1] = tx.matrixInfo.nonZeros_[tx.hDepPos_];
            mObj.nz[mObj.rp[tx.currentIndex2_ + 1] - 1]                  = tx.matrixInfo.nonZeros_.back();
        }
        for (auto& cc : ccvss_) {
            cc.matrixInfo.nonZeros_[cc.hDepPos_] *= r;
            mObj.nz[mObj.rp[cc.indexInfo.currentIndex_.value() + 1] - 1] = cc.matrixInfo.nonZeros_[cc.hDepPos_];
        }
        for (auto& vc : vccss_) {
            vc.matrixInfo.nonZeros_.back() *= r;
            mObj.nz[mObj.rp[vc.indexInfo.currentIndex_.value() + 1] - 1] = vc.matrixInfo.nonZeros_.back();
        }
    }
    if (atyp_ == AnalysisType::Voltage) {
        for (auto& ind : inductors_) {
            const int64_t row = ind.indexInfo.currentIndex_.value();
            for (int64_t k = mObj.rp[row]; k < mObj.rp[row + 1]; ++k) {
                if (mObj.ci[k] >= nNodes) { mObj.nz[k] /= r; }
            }
        }
    }
    for (size_t j = 0; j < nonlinearInductors_.size(); ++j) {
        auto& ind = inductors_[nonlinearInductors_[j]];
        ind.matrixInfo.nonZeros_[ind.self_index()] = mObj.nz[nonlinearNz_[j]];
    }
    for (auto& cap : capacitors_) {
        const double scale = (atyp_ == AnalysisType::Voltage) ? r : (r * r);
        cap.matrixInfo.nonZeros_.back() *= scale;
        mObj.nz[mObj.rp[cap.indexInfo.currentIndex_.value() + 1] - 1] = cap.matrixInfo.nonZeros_.back();
    }
    for (auto& nw : nanowires_) {
        nw.update_timestep(newH);
        mObj.nz[nw.nzBackIndex_] = nw.matrixInfo.nonZeros_.back();
    }
#ifndef SLU
    if (usePartitions_) {
        const int64_t N = static_cast<int64_t>(mObj.rp.size()) - 1;
        for (auto& part : partitions_) {
            for (int64_t locR = 0; locR < part.n; ++locR) {
                const int64_t globR = part.globalRows[locR];
                if (globR >= 0 && globR < N) {
                    const int64_t rowStart = mObj.rp[globR];
                    const int64_t rowLen   = mObj.rp[globR + 1] - rowStart;
                    const int64_t pStart   = part.rp[locR];
                    if (part.rp[locR + 1] - pStart == rowLen) {
                        for (int64_t d = 0; d < rowLen; ++d) {
                            part.nz[pStart + d] = mObj.nz[rowStart + d];
                        }
                    }
                }
            }
            part.needsLU = true;
        }
    }
#endif
    refactor_lu(mObj);
    needsLU_ = false;
}


bool Simulation::setup_nodal_partitions(Matrix& mObj) {
#ifndef SLU
    useNodalPartitions_ = false;
    for (auto& part : nodalPartitions_) {
        if (part.symbolic) { klu_l_free_symbolic(&part.symbolic, &part.common); }
        if (part.numeric) { klu_l_free_numeric(&part.numeric, &part.common); }
    }
    nodalPartitions_.clear();

    if (txlines_.empty() || nodalNRed_ < 32) { return false; }

    std::vector<int32_t> parent(static_cast<size_t>(nodalNRed_));
    for (int32_t i = 0; i < nodalNRed_; ++i) { parent[i] = i; }
    auto find_root = [&](int32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x         = parent[x];
        }
        return x;
    };
    auto unite = [&](int32_t a, int32_t b) {
        if (a < 0 || a >= nodalNRed_ || b < 0 || b >= nodalNRed_) { return; }
        if (nodalIsDirichletRed_[a] || nodalIsDirichletRed_[b]) { return; }
        const int32_t ra = find_root(a);
        const int32_t rb = find_root(b);
        if (ra != rb) { parent[rb] = ra; }
    };

    for (int32_t r = 0; r < nodalNRed_; ++r) {
        if (nodalIsDirichletRed_[r]) { continue; }
        for (int64_t k = nodalRp_[r]; k < nodalRp_[r + 1]; ++k) {
            const int32_t c = static_cast<int32_t>(nodalCi_[k]);
            if (c >= 0 && c < nodalNRed_ && !nodalIsDirichletRed_[c]) { unite(r, c); }
        }
    }
    for (const auto& gj : nodalJJs_) { unite(gj.posIdx, gj.negIdx); }
    for (const auto& gr : nodalRess_) { unite(gr.posIdx, gr.negIdx); }
    for (const auto& gi : nodalInds_) {
        if (gi.g > 0.0) {
            unite(gi.posIdx, gi.negIdx);
        } else if (gi.mutCount > 0) {
            if (gi.posIdx >= 0) { unite(gi.curIdx, gi.posIdx); }
            if (gi.negIdx >= 0) { unite(gi.curIdx, gi.negIdx); }
        }
    }
    for (const auto& gc : nodalCaps_) { unite(gc.posIdx, gc.negIdx); }
    for (const auto& gcs : nodalCSs_) { unite(gcs.posIdx, gcs.negIdx); }
    for (const auto& gvs : nodalVSs_) {
        if (!nodalIsDirichletRed_[gvs.curIdx]) {
            if (gvs.posIdx >= 0) { unite(gvs.curIdx, gvs.posIdx); }
            if (gvs.negIdx >= 0) { unite(gvs.curIdx, gvs.negIdx); }
        }
    }
    for (const auto& gcc : nodalCCVSs_) {
        if (gcc.posIdx >= 0) { unite(gcc.curIdx, gcc.posIdx); }
        if (gcc.negIdx >= 0) { unite(gcc.curIdx, gcc.negIdx); }
    }
    for (const auto& gvc : nodalVCCSs_) {
        if (gvc.posIdx2 >= 0) { unite(gvc.curIdx, gvc.posIdx2); }
        if (gvc.negIdx2 >= 0) { unite(gvc.curIdx, gvc.negIdx2); }
    }
    for (const auto& th : nodalTxHalves_) { unite(th.posIdx, th.negIdx); }
    for (const auto& rt : nodalRelTraces_) { unite(rt.posIdx, rt.negIdx); }

    std::vector<int32_t> txNode1(txlines_.size(), -1);
    std::vector<int32_t> txNode2(txlines_.size(), -1);
    for (const auto& th : nodalTxHalves_) {
        const int32_t u = (th.posIdx >= 0) ? th.posIdx : ((th.negIdx >= 0) ? th.negIdx : -1);
        if (th.isPort2 == 0) {
            txNode1[th.txIdx] = u;
        } else {
            txNode2[th.txIdx] = u;
        }
    }

    if (parallel_) {
        std::vector<int32_t> compSize(static_cast<size_t>(nodalNRed_), 0);
        std::vector<int32_t> compJJs(static_cast<size_t>(nodalNRed_), 0);
        int32_t              numActiveComps = 0;
        for (int32_t r = 0; r < nodalNRed_; ++r) {
            if (nodalIsDirichletRed_[r]) { continue; }
            const int32_t rt = find_root(r);
            if (compSize[rt] == 0) { ++numActiveComps; }
            ++compSize[rt];
        }
        for (const auto& gj : nodalJJs_) {
            const int32_t u = (gj.posIdx >= 0) ? gj.posIdx : ((gj.negIdx >= 0) ? gj.negIdx : -1);
            if (u >= 0) { ++compJJs[find_root(u)]; }
        }
        std::vector<size_t> txOrder(txlines_.size());
        for (size_t idx = 0; idx < txlines_.size(); ++idx) { txOrder[idx] = idx; }
        std::sort(txOrder.begin(), txOrder.end(), [&](size_t a, size_t b) {
            return txlines_[a].timestepDelay_ < txlines_[b].timestepDelay_;
        });
        int32_t maxInitComp = 0;
        for (int32_t r = 0; r < nodalNRed_; ++r) {
            if (!nodalIsDirichletRed_[r] && parent[r] == r) {
                maxInitComp = std::max<int32_t>(maxInitComp, compSize[r]);
            }
        }

        // Pass 1: Absorb passive 0-JJ PTL-via / stub islands across shortest PTLs
        for (size_t txIdx : txOrder) {
            const int32_t u1 = txNode1[txIdx];
            const int32_t u2 = txNode2[txIdx];
            if (u1 < 0 || u2 < 0) { continue; }
            const int32_t r1 = find_root(u1);
            const int32_t r2 = find_root(u2);
            if (r1 == r2 || numActiveComps <= 2) { continue; }
            if ((compJJs[r1] == 0 && compSize[r1] <= 8) || (compJJs[r2] == 0 && compSize[r2] <= 8)) {
                parent[r2]    = r1;
                compSize[r1] += compSize[r2];
                compJJs[r1]  += compJJs[r2];
                --numActiveComps;
            }
        }

        // Pass 2: Transactional level-by-level short-PTL coarsening for k < 4 within 2x initial max block size
        const int32_t minTargetParts = 32;
        const int32_t maxAllowedComp = maxInitComp * 2;
        size_t        ordIdx         = 0;
        while (ordIdx < txOrder.size()) {
            const int64_t curK = txlines_[txOrder[ordIdx]].timestepDelay_;
            if (curK >= 4) { break; }
            size_t nextOrd = ordIdx;
            while (nextOrd < txOrder.size() && txlines_[txOrder[nextOrd]].timestepDelay_ == curK) { ++nextOrd; }
            bool hasInterAtK = false;
            for (size_t m = ordIdx; m < nextOrd; ++m) {
                const int32_t u1 = txNode1[txOrder[m]];
                const int32_t u2 = txNode2[txOrder[m]];
                if (u1 >= 0 && u2 >= 0 && find_root(u1) != find_root(u2)) {
                    hasInterAtK = true;
                    break;
                }
            }
            if (hasInterAtK) {
                auto    savedParent = parent;
                auto    savedSize   = compSize;
                auto    savedJJs    = compJJs;
                int32_t savedActive = numActiveComps;
                bool    levelOk     = true;
                for (size_t m = ordIdx; m < nextOrd; ++m) {
                    const int32_t u1 = txNode1[txOrder[m]];
                    const int32_t u2 = txNode2[txOrder[m]];
                    if (u1 < 0 || u2 < 0) { continue; }
                    const int32_t r1 = find_root(u1);
                    const int32_t r2 = find_root(u2);
                    if (r1 == r2) { continue; }
                    if (numActiveComps <= minTargetParts || compSize[r1] + compSize[r2] > maxAllowedComp) {
                        levelOk = false;
                        break;
                    }
                    parent[r2]    = r1;
                    compSize[r1] += compSize[r2];
                    compJJs[r1]  += compJJs[r2];
                    --numActiveComps;
                }
                if (!levelOk) {
                    parent         = std::move(savedParent);
                    compSize       = std::move(savedSize);
                    compJJs        = std::move(savedJJs);
                    numActiveComps = savedActive;
                    break;
                }
            }
            ordIdx = nextOrd;
        }
    }

    int64_t kMin = 8192;
    for (size_t txIdx = 0; txIdx < txlines_.size(); ++txIdx) {
        const int32_t u1 = txNode1[txIdx];
        const int32_t u2 = txNode2[txIdx];
        if (u1 >= 0 && u2 >= 0 && find_root(u1) == find_root(u2)) { continue; }
        kMin = std::min<int64_t>(kMin, txlines_[txIdx].timestepDelay_);
    }
    windowSize_ = (kMin >= 1) ? std::min<int64_t>(kMin, std::max<int64_t>(1, simSize_)) : 0;
    if (windowSize_ < (parallel_ ? 2 : 32)) { return false; }
    for (auto& tx : txlines_) {
        const int64_t reqHist = std::max<int64_t>(tx.histSize_, tx.timestepDelay_ + windowSize_ + 4);
        if (reqHist > tx.histSize_) {
            std::vector<TransmissionLine::TxHistEntry> newHist(
                    static_cast<size_t>(reqHist), TransmissionLine::TxHistEntry{});
            if (tx.loadedSteps_ > 0 && !tx.hist_.empty()) {
                const int64_t startStep = std::max<int64_t>(0, tx.loadedSteps_ - tx.histSize_);
                for (int64_t st = startStep; st < tx.loadedSteps_; ++st) {
                    newHist[st % reqHist] = tx.hist_[st % tx.histSize_];
                }
            }
            tx.hist_     = std::move(newHist);
            tx.histSize_ = reqHist;
        }
    }

    std::unordered_map<int32_t, int32_t> rootToPart;
    std::vector<int32_t>                 rowPart(static_cast<size_t>(nodalNRed_), -1);
    for (int32_t r = 0; r < nodalNRed_; ++r) {
        if (nodalIsDirichletRed_[r]) { continue; }
        const int32_t root = find_root(r);
        auto          it   = rootToPart.find(root);
        if (it == rootToPart.end()) {
            const int32_t newPart = static_cast<int32_t>(rootToPart.size());
            rootToPart.emplace(root, newPart);
            rowPart[r] = newPart;
        } else {
            rowPart[r] = it->second;
        }
    }

    const int32_t nParts = static_cast<int32_t>(rootToPart.size());
    if (nParts < 2) { return false; }

    std::vector<int32_t> estPartN(static_cast<size_t>(nParts), 0);
    int32_t              maxPartN = 0;
    for (int32_t r = 0; r < nodalNRed_; ++r) {
        if (!nodalIsDirichletRed_[r]) {
            const int32_t cnt = ++estPartN[rowPart[r]];
            maxPartN          = std::max<int32_t>(maxPartN, cnt);
        }
    }
    if (maxPartN * 4 > nodalNRed_ * 3) { return false; }

    nodalPartitions_.resize(static_cast<size_t>(nParts));
    std::vector<int32_t> globalRedToLocal(static_cast<size_t>(nodalNRed_), -1);
    for (int32_t r = 0; r < nodalNRed_; ++r) {
        if (nodalIsDirichletRed_[r]) { continue; }
        const int32_t p     = rowPart[r];
        globalRedToLocal[r] = nodalPartitions_[p].n++;
        nodalPartitions_[p].redRows.push_back(r);
    }

    auto part_of_nodes = [&](int32_t posIdx, int32_t negIdx) -> int32_t {
        if (posIdx >= 0) { return rowPart[posIdx]; }
        if (negIdx >= 0) { return rowPart[negIdx]; }
        return 0;
    };

    std::vector<std::unordered_map<int32_t, int32_t>> partDirToLocal(static_cast<size_t>(nParts));
    auto ensure_dir_in_part = [&](int32_t p, int32_t dRed) -> int32_t {
        auto& mp = partDirToLocal[p];
        auto  it = mp.find(dRed);
        if (it != mp.end()) { return it->second; }
        auto&         part = nodalPartitions_[p];
        const int32_t locD = part.n++;
        mp.emplace(dRed, locD);
        part.redRows.push_back(dRed);
        part.dirLocalRows.push_back(locD);
        part.dirGlobalIdx.push_back(dRed);
        return locD;
    };
    auto remap_enc_node = [&](int32_t p, int32_t encIdx) -> int32_t {
        if (encIdx >= 0) { return globalRedToLocal[encIdx]; }
        if (encIdx == -1) { return -1; }
        const int32_t dRed = -encIdx - 2;
        const int32_t locD = ensure_dir_in_part(p, dRed);
        return -(locD + 2);
    };

    for (int32_t p = 0; p < nParts; ++p) {
        const int32_t nNonDir = nodalPartitions_[p].n;
        for (int32_t locR = 0; locR < nNonDir; ++locR) {
            const int32_t r = nodalPartitions_[p].redRows[locR];
            for (int64_t k = nodalRp_[r]; k < nodalRp_[r + 1]; ++k) {
                const int32_t c = static_cast<int32_t>(nodalCi_[k]);
                if (c >= 0 && c < nodalNRed_ && nodalIsDirichletRed_[c]) { ensure_dir_in_part(p, c); }
            }
        }
    }

    std::vector<int32_t> jjPart(nodalJJs_.size(), 0);
    std::vector<int32_t> jjLocalIdx(nodalJJs_.size(), 0);
    for (size_t idx = 0; idx < nodalJJs_.size(); ++idx) {
        GpuJJ         gj = nodalJJs_[idx];
        const int32_t p  = part_of_nodes(gj.posIdx, gj.negIdx);
        jjPart[idx]      = p;
        jjLocalIdx[idx]  = static_cast<int32_t>(nodalPartitions_[p].jjs.size());
        gj.posIdx        = remap_enc_node(p, gj.posIdx);
        gj.negIdx        = remap_enc_node(p, gj.negIdx);
        nodalPartitions_[p].jjs.push_back(gj);
        nodalPartitions_[p].jjOrigIdx.push_back(static_cast<int64_t>(idx));
    }

    for (const auto& grOrig : nodalRess_) {
        GpuRes        gr = grOrig;
        const int32_t p  = part_of_nodes(gr.posIdx, gr.negIdx);
        gr.posIdx        = remap_enc_node(p, gr.posIdx);
        gr.negIdx        = remap_enc_node(p, gr.negIdx);
        nodalPartitions_[p].ress.push_back(gr);
    }

    std::vector<int32_t> indPart(nodalInds_.size(), -1);
    std::vector<int32_t> indLocalIdx(nodalInds_.size(), -1);
    for (size_t idx = 0; idx < nodalInds_.size(); ++idx) {
        const GpuInd& gi = nodalInds_[idx];
        if (gi.g == 0.0 && gi.mutCount == 0) { continue; }
        const int32_t p  = (gi.g > 0.0) ? part_of_nodes(gi.posIdx, gi.negIdx) : rowPart[gi.curIdx];
        indPart[idx]     = p;
        indLocalIdx[idx] = static_cast<int32_t>(nodalPartitions_[p].inds.size());
        GpuInd giLoc     = gi;
        giLoc.posIdx     = remap_enc_node(p, gi.posIdx);
        giLoc.negIdx     = remap_enc_node(p, gi.negIdx);
        if (gi.g == 0.0) { giLoc.curIdx = globalRedToLocal[gi.curIdx]; }
        nodalPartitions_[p].inds.push_back(giLoc);
    }
    for (size_t idx = 0; idx < nodalInds_.size(); ++idx) {
        const int32_t p = indPart[idx];
        if (p < 0) { continue; }
        const GpuInd& origGi  = nodalInds_[idx];
        GpuInd&       partGi  = nodalPartitions_[p].inds[indLocalIdx[idx]];
        partGi.mutStart       = static_cast<int32_t>(nodalPartitions_[p].muts.size());
        for (int32_t m = origGi.mutStart; m < origGi.mutStart + origGi.mutCount; ++m) {
            GpuMut gm        = nodalMuts_[m];
            gm.targetIndIdx  = indLocalIdx[gm.targetIndIdx];
            gm.targetCurIdx  = globalRedToLocal[gm.targetCurIdx];
            nodalPartitions_[p].muts.push_back(gm);
        }
        partGi.mutCount = static_cast<int32_t>(nodalPartitions_[p].muts.size()) - partGi.mutStart;
    }

    for (const auto& gcOrig : nodalCaps_) {
        GpuCap        gc = gcOrig;
        const int32_t p  = part_of_nodes(gc.posIdx, gc.negIdx);
        gc.posIdx        = remap_enc_node(p, gc.posIdx);
        gc.negIdx        = remap_enc_node(p, gc.negIdx);
        nodalPartitions_[p].caps.push_back(gc);
    }

    for (const auto& gcsOrig : nodalCSs_) {
        GpuCS         gcs = gcsOrig;
        const int32_t p   = part_of_nodes(gcs.posIdx, gcs.negIdx);
        gcs.posIdx        = remap_enc_node(p, gcs.posIdx);
        gcs.negIdx        = remap_enc_node(p, gcs.negIdx);
        nodalPartitions_[p].css.push_back(gcs);
    }

    for (const auto& gvsOrig : nodalVSs_) {
        if (nodalIsDirichletRed_[gvsOrig.curIdx]) { continue; }
        GpuVS         gvs = gvsOrig;
        const int32_t p   = rowPart[gvs.curIdx];
        gvs.posIdx        = remap_enc_node(p, gvs.posIdx);
        gvs.negIdx        = remap_enc_node(p, gvs.negIdx);
        gvs.curIdx        = globalRedToLocal[gvs.curIdx];
        nodalPartitions_[p].vss.push_back(gvs);
    }

    for (const auto& gpsOrig : nodalPSs_) {
        if (nodalIsDirichletRed_[gpsOrig.curIdx]) { continue; }
        GpuPS         gps = gpsOrig;
        const int32_t p   = rowPart[gps.curIdx];
        gps.curIdx        = globalRedToLocal[gps.curIdx];
        nodalPartitions_[p].pss.push_back(gps);
    }

    for (const auto& gccOrig : nodalCCVSs_) {
        GpuCCVS       gcc = gccOrig;
        const int32_t p   = rowPart[gcc.curIdx];
        gcc.posIdx        = remap_enc_node(p, gcc.posIdx);
        gcc.negIdx        = remap_enc_node(p, gcc.negIdx);
        gcc.curIdx        = globalRedToLocal[gcc.curIdx];
        nodalPartitions_[p].ccvss.push_back(gcc);
    }

    for (const auto& gvcOrig : nodalVCCSs_) {
        GpuVCCS       gvc = gvcOrig;
        const int32_t p   = rowPart[gvc.curIdx];
        gvc.posIdx2       = remap_enc_node(p, gvc.posIdx2);
        gvc.negIdx2       = remap_enc_node(p, gvc.negIdx2);
        gvc.curIdx        = globalRedToLocal[gvc.curIdx];
        nodalPartitions_[p].vccss.push_back(gvc);
    }

    for (const auto& thOrig : nodalTxHalves_) {
        GpuTxHalf     th = thOrig;
        const int32_t p  = part_of_nodes(th.posIdx, th.negIdx);
        th.posIdx        = remap_enc_node(p, th.posIdx);
        th.negIdx        = remap_enc_node(p, th.negIdx);
        nodalPartitions_[p].txHalves.push_back(th);
    }

    const int64_t N = static_cast<int64_t>(mObj.rp.size()) - 1;
    for (size_t tIdx = 0; tIdx < nodalRelTraces_.size(); ++tIdx) {
        const int64_t globR = !mObj.relevantTraces.empty() ? mObj.relevantIndices[tIdx] : static_cast<int64_t>(tIdx);
        if (globR < 0 || globR >= N || !results.xVector[globR].has_value()) { continue; }
        GpuRelTrace   rt = nodalRelTraces_[tIdx];
        int32_t       p  = 0;
        if (rt.traceType == 0) {
            if (rt.localAbsIdx >= 0 && rt.localAbsIdx < nodalNRed_) {
                if (nodalIsDirichletRed_[rt.localAbsIdx]) {
                    p              = 0;
                    rt.localAbsIdx = ensure_dir_in_part(0, rt.localAbsIdx);
                } else {
                    p              = rowPart[rt.localAbsIdx];
                    rt.localAbsIdx = globalRedToLocal[rt.localAbsIdx];
                }
            } else {
                p              = 0;
                rt.localAbsIdx = -1;
            }
        } else if (rt.traceType == 1 || rt.traceType == 2) {
            p         = jjPart[rt.jjIdx];
            rt.jjIdx  = jjLocalIdx[rt.jjIdx];
            rt.posIdx = remap_enc_node(p, rt.posIdx);
            rt.negIdx = remap_enc_node(p, rt.negIdx);
        } else {
            p         = part_of_nodes(rt.posIdx, rt.negIdx);
            rt.posIdx = remap_enc_node(p, rt.posIdx);
            rt.negIdx = remap_enc_node(p, rt.negIdx);
        }
        nodalPartitions_[p].relTraces.push_back(rt);
        nodalPartitions_[p].traceGlobalRows.push_back(globR);
    }

    std::vector<std::pair<int64_t, double>> rowBuf;
    for (int32_t p = 0; p < nParts; ++p) {
        auto&         part    = nodalPartitions_[p];
        const int32_t nNonDir = part.n - static_cast<int32_t>(part.dirLocalRows.size());
        part.rp.reserve(static_cast<size_t>(part.n + 1));
        for (int32_t locR = 0; locR < nNonDir; ++locR) {
            part.rp.push_back(static_cast<int64_t>(part.ci.size()));
            const int32_t r = part.redRows[locR];
            rowBuf.clear();
            for (int64_t k = nodalRp_[r]; k < nodalRp_[r + 1]; ++k) {
                const int32_t c    = static_cast<int32_t>(nodalCi_[k]);
                const int32_t locC = nodalIsDirichletRed_[c] ? partDirToLocal[p][c] : globalRedToLocal[c];
                rowBuf.emplace_back(static_cast<int64_t>(locC), nodalNz_[k]);
            }
            std::sort(rowBuf.begin(), rowBuf.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (const auto& kv : rowBuf) {
                part.ci.push_back(kv.first);
                part.nz.push_back(kv.second);
            }
        }
        for (size_t d = 0; d < part.dirLocalRows.size(); ++d) {
            const int32_t locD = part.dirLocalRows[d];
            const int32_t dRed = part.dirGlobalIdx[d];
            part.rp.push_back(static_cast<int64_t>(part.ci.size()));
            part.ci.push_back(static_cast<int64_t>(locD));
            part.nz.push_back(nodalDirichletSign_[dRed]);
        }
        part.rp.push_back(static_cast<int64_t>(part.ci.size()));
        part.xLocal.assign(static_cast<size_t>(part.n), 0.0);
        part.bLocal.assign(static_cast<size_t>(part.n), 0.0);

        auto find_part_csr = [&](int32_t locRow, int32_t locCol) -> int32_t {
            if (locRow < 0 || locRow >= nNonDir || locCol < 0 || locCol >= part.n) { return -1; }
            const auto itBegin = part.ci.begin() + part.rp[locRow];
            const auto itEnd   = part.ci.begin() + part.rp[locRow + 1];
            const auto it      = std::lower_bound(itBegin, itEnd, static_cast<int64_t>(locCol));
            if (it == itEnd || *it != static_cast<int64_t>(locCol)) { return -1; }
            return static_cast<int32_t>(std::distance(part.ci.begin(), it));
        };
        for (auto& gj : part.jjs) {
            const int32_t locRowP = (gj.posIdx >= 0) ? gj.posIdx : -1;
            const int32_t locRowQ = (gj.negIdx >= 0) ? gj.negIdx : -1;
            const int32_t locColP = (gj.posIdx >= 0) ? gj.posIdx : ((gj.posIdx <= -2) ? (-gj.posIdx - 2) : -1);
            const int32_t locColQ = (gj.negIdx >= 0) ? gj.negIdx : ((gj.negIdx <= -2) ? (-gj.negIdx - 2) : -1);
            gj.nzIdxPP            = find_part_csr(locRowP, locColP);
            gj.nzIdxQQ            = find_part_csr(locRowQ, locColQ);
            gj.nzIdxPQ            = find_part_csr(locRowP, locColQ);
            gj.nzIdxQP            = find_part_csr(locRowQ, locColP);
        }
    }

    bool anyFail = false;
#ifdef _OPENMP
    if (parallel_ && nParts >= 4) {
        const int nThreads = std::min<int>(32, std::min<int>(omp_get_max_threads(), nParts));
#pragma omp parallel for schedule(static) num_threads(nThreads) reduction(|| : anyFail)
        for (int32_t p = 0; p < nParts; ++p) {
            auto& part = nodalPartitions_[p];
            klu_l_defaults(&part.common);
            part.symbolic = klu_l_analyze(part.n, part.rp.data(), part.ci.data(), &part.common);
            part.numeric
                    = klu_l_factor(part.rp.data(), part.ci.data(), part.nz.data(), part.symbolic, &part.common);
            if (!part.symbolic || !part.numeric || part.common.status != KLU_OK) { anyFail = true; }
        }
    } else
#endif
    {
        for (int32_t p = 0; p < nParts; ++p) {
            auto& part = nodalPartitions_[p];
            klu_l_defaults(&part.common);
            part.symbolic = klu_l_analyze(part.n, part.rp.data(), part.ci.data(), &part.common);
            part.numeric
                    = klu_l_factor(part.rp.data(), part.ci.data(), part.nz.data(), part.symbolic, &part.common);
            if (!part.symbolic || !part.numeric || part.common.status != KLU_OK) {
                anyFail = true;
                break;
            }
        }
    }
    if (anyFail) {
        for (auto& part : nodalPartitions_) {
            if (part.symbolic) { klu_l_free_symbolic(&part.symbolic, &part.common); }
            if (part.numeric) { klu_l_free_numeric(&part.numeric, &part.common); }
        }
        nodalPartitions_.clear();
        return false;
    }

    useNodalPartitions_ = true;
    if (verb_ >= 1) {
        std::cout << "JoSIM: Partitioned Nodal Solver (N = " << N << " -> N_red = " << nodalNRed_ << ") into "
                  << nParts << " independent KLU blocks (max block = " << maxPartN
                  << " eqns, PTL window W = " << windowSize_ << " steps)\n";
    }
    return true;
#else
    (void) mObj;
    return false;
#endif
}

bool Simulation::setup_cpu_nodal(Matrix& mObj) {
#ifndef SLU
    if (nodalActive_ && (useNodalPartitions_ || (SymbolicRed_ && NumericRed_))) { return true; }
    if (SymbolicRed_) { klu_l_free_symbolic(&SymbolicRed_, &CommonRed_); }
    if (NumericRed_) { klu_l_free_numeric(&NumericRed_, &CommonRed_); }
    if (!build_nodal_system(mObj) || nodalNRed_ <= 0) { return false; }

    if (!gpu_ && mcRuns_ <= 1 && setup_nodal_partitions(mObj)) {
        nodalActive_ = true;
        return true;
    }

    klu_l_defaults(&CommonRed_);
    if (gpu_ && (gpuMode_ == 4 || gpuMode_ == 1)) {
        CommonRed_.btf   = 0;
        CommonRed_.scale = 0;
    }
    SymbolicRed_ = klu_l_analyze(nodalNRed_, nodalRp_.data(), nodalCi_.data(), &CommonRed_);
    NumericRed_  = klu_l_factor(nodalRp_.data(), nodalCi_.data(), nodalNz_.data(), SymbolicRed_, &CommonRed_);
    if (CommonRed_.btf == 0 && (!NumericRed_ || CommonRed_.status != KLU_OK)) {
        if (NumericRed_) { klu_l_free_numeric(&NumericRed_, &CommonRed_); }
        if (SymbolicRed_) { klu_l_free_symbolic(&SymbolicRed_, &CommonRed_); }
        klu_l_defaults(&CommonRed_);
        SymbolicRed_ = klu_l_analyze(nodalNRed_, nodalRp_.data(), nodalCi_.data(), &CommonRed_);
        NumericRed_  = klu_l_factor(nodalRp_.data(), nodalCi_.data(), nodalNz_.data(), SymbolicRed_, &CommonRed_);
    }
    if (!SymbolicRed_ || !NumericRed_ || CommonRed_.status != KLU_OK) { return false; }
    const int64_t N = static_cast<int64_t>(mObj.rp.size()) - 1;
    nodalX_.assign(static_cast<size_t>(nodalNRed_), 0.0);
    nodalB_.assign(static_cast<size_t>(nodalNRed_), 0.0);
    for (int64_t r = 0; r < N; ++r) {
        const int32_t redR = nodalPermToSolver_[r];
        if (redR >= 0 && redR < nodalNRed_) { nodalX_[redR] = x_[r]; }
    }
    nodalActive_ = true;
    if (verb_ >= 1 && !gpu_) {
        std::cout << "JoSIM: Initialized Schur-Complement Nodal Solver (N = " << N << " -> N_red = "
                  << nodalNRed_ << ", nnz(L+U) = " << (NumericRed_->lnz + NumericRed_->unz) << ")\n";
    }
    return true;
#else
    (void) mObj;
    return false;
#endif
}

bool Simulation::setup_gpu_nodal(Matrix& mObj) {
#if defined(JOSIM_CUDA) && !defined(SLU)
    if (mcRuns_ > 1) { return false; }
    if (nodalActive_ && cudaSolver_) { return true; }
    if ((!SymbolicRed_ || !NumericRed_) && !setup_cpu_nodal(mObj)) { return false; }
    if (CommonRed_.btf != 0 || CommonRed_.scale != 0 || SymbolicRed_->nblocks != 1 || !SymbolicRed_->Q
        || !NumericRed_->Pnum) {
        return false;
    }
    const int64_t N     = static_cast<int64_t>(mObj.rp.size()) - 1;
    const int64_t nRed  = nodalNRed_;
    const int64_t lnz   = NumericRed_->lnz;
    const int64_t unz   = NumericRed_->unz;
    const int64_t nnzA  = static_cast<int64_t>(nodalCi_.size());
    if (nRed < 8 || lnz <= 0 || unz <= 0 || (lnz + unz) > 60000000) { return false; }

    std::vector<int64_t> Lp64(nRed + 1), Li64(lnz), Up64(nRed + 1), Ui64(unz);
    std::vector<int64_t> Fp64(nRed + 1), Fi64(1), P64(nRed), Q64(nRed), R64(nRed + 1);
    std::vector<double>  Lx(lnz), Ux(unz), Fx(1), Rs(nRed);
    if (!klu_l_extract(NumericRed_,
                       SymbolicRed_,
                       Lp64.data(),
                       Li64.data(),
                       Lx.data(),
                       Up64.data(),
                       Ui64.data(),
                       Ux.data(),
                       Fp64.data(),
                       Fi64.data(),
                       Fx.data(),
                       P64.data(),
                       Q64.data(),
                       Rs.data(),
                       R64.data(),
                       &CommonRed_)) {
        return false;
    }

    std::vector<int32_t> P(nRed), Q(nRed);
    for (int64_t i = 0; i < nRed; ++i) {
        P[i] = static_cast<int32_t>(Q64[i]);
        Q[i] = static_cast<int32_t>(P64[i]);
    }

    // Build sorted CSR factors L_csr = U_klu^T * D^{-1} (unit diagonal) and U_csr = D * L_klu^T
    std::vector<double>                     diagD(nRed, 1.0);
    std::vector<int32_t>                    csrRowPtrL(nRed + 1, 0), csrColIndL(unz, 0);
    std::vector<double>                     csrValL(unz, 0.0);
    std::vector<std::pair<int32_t, double>> rowBuf;
    for (int64_t r = 0; r < nRed; ++r) {
        const int64_t kStart = Up64[r];
        const int64_t kEnd   = Up64[r + 1];
        csrRowPtrL[r]        = static_cast<int32_t>(kStart);
        rowBuf.clear();
        for (int64_t k = kStart; k < kEnd; ++k) {
            rowBuf.emplace_back(static_cast<int32_t>(Ui64[k]), Ux[k]);
        }
        std::sort(rowBuf.begin(), rowBuf.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        if (rowBuf.empty() || rowBuf.back().first != static_cast<int32_t>(r) || rowBuf.back().second == 0.0) {
            return false;
        }
        diagD[r] = rowBuf.back().second;
        for (size_t idx = 0; idx < rowBuf.size(); ++idx) {
            const int32_t col        = rowBuf[idx].first;
            csrColIndL[kStart + idx] = col;
            csrValL[kStart + idx]    = (col == static_cast<int32_t>(r)) ? 1.0 : (rowBuf[idx].second / diagD[col]);
        }
    }
    csrRowPtrL[nRed] = static_cast<int32_t>(unz);

    std::vector<int32_t> csrRowPtrU(nRed + 1, 0), csrColIndU(lnz, 0);
    std::vector<double>  csrValU(lnz, 0.0);
    for (int64_t r = 0; r < nRed; ++r) {
        const int64_t kStart = Lp64[r];
        const int64_t kEnd   = Lp64[r + 1];
        csrRowPtrU[r]        = static_cast<int32_t>(kStart);
        rowBuf.clear();
        for (int64_t k = kStart; k < kEnd; ++k) {
            rowBuf.emplace_back(static_cast<int32_t>(Li64[k]), Lx[k]);
        }
        std::sort(rowBuf.begin(), rowBuf.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        if (rowBuf.empty() || rowBuf.front().first != static_cast<int32_t>(r)) { return false; }
        const double dR = diagD[r];
        for (size_t idx = 0; idx < rowBuf.size(); ++idx) {
            csrColIndU[kStart + idx] = rowBuf[idx].first;
            csrValU[kStart + idx]    = rowBuf[idx].second * dR;
        }
    }
    csrRowPtrU[nRed] = static_cast<int32_t>(lnz);

    std::vector<int32_t> csrRowPtrA(nRed + 1), csrColIndA(nnzA);
    for (int64_t r = 0; r <= nRed; ++r) { csrRowPtrA[r] = static_cast<int32_t>(nodalRp_[r]); }
    for (int64_t k = 0; k < nnzA; ++k) { csrColIndA[k] = static_cast<int32_t>(nodalCi_[k]); }

    std::vector<GpuTxLine>      gpuTxLines(txlines_.size());
    std::vector<GpuTxHistEntry> gpuTxHist;
    int32_t                     histOff = 0;
    int64_t                     kMin    = simSize_ > 0 ? simSize_ : 1;
    for (size_t idx = 0; idx < txlines_.size(); ++idx) {
        const auto& tx   = txlines_[idx];
        GpuTxLine&  gtx  = gpuTxLines[idx];
        gtx.z0           = tx.netlistInfo.value_;
        gtx.atten        = tx.atten_;
        gtx.k            = tx.timestepDelay_;
        gtx.fracDelay    = tx.fracDelay_;
        gtx.loadedSteps  = tx.loadedSteps_;
        gtx.histOffset   = histOff;
        gtx.histSize     = static_cast<int32_t>(tx.histSize_);
        histOff         += gtx.histSize;
        if (tx.timestepDelay_ < kMin) { kMin = tx.timestepDelay_; }
        for (const auto& h : tx.hist_) { gpuTxHist.push_back({h.v1, h.v2, h.i1, h.i2}); }
    }
    if (txlines_.empty()) {
        windowSize_ = std::max<int64_t>(1, std::min<int64_t>(simSize_, 1024));
    } else {
        windowSize_ = std::max<int64_t>(1, std::min<int64_t>(simSize_, std::min<int64_t>(kMin, 256)));
    }

    std::vector<double> xInit(static_cast<size_t>(N), 0.0);
    for (int64_t origR = 0; origR < N; ++origR) { xInit[nodalPermToSolver_[origR]] = x_[origR]; }

    cudaSolver_   = std::make_unique<CudaPartitionSolver>();
    const bool ok = cudaSolver_->initialize_monolithic_full(static_cast<int32_t>(N),
                                                            static_cast<int32_t>(mObj.sourcegen.size()),
                                                            static_cast<int32_t>(windowSize_),
                                                            static_cast<int32_t>(nodalRelTraces_.size()),
                                                            static_cast<int32_t>(numKeptSteps_),
                                                            simSize_,
                                                            stepSize_,
                                                            (atyp_ == AnalysisType::Voltage) ? 0 : 1,
                                                            csrRowPtrA,
                                                            csrColIndA,
                                                            nodalNz_,
                                                            csrRowPtrL,
                                                            csrColIndL,
                                                            csrValL,
                                                            csrRowPtrU,
                                                            csrColIndU,
                                                            csrValU,
                                                            P,
                                                            Q,
                                                            xInit,
                                                            nodalJJs_,
                                                            nodalRess_,
                                                            nodalInds_,
                                                            nodalMuts_,
                                                            nodalCaps_,
                                                            nodalVSs_,
                                                            nodalPSs_,
                                                            nodalCSs_,
                                                            nodalCCVSs_,
                                                            nodalVCCSs_,
                                                            nodalTxHalves_,
                                                            gpuTxLines,
                                                            gpuTxHist,
                                                            nodalRelTraces_,
                                                            keptSlot_,
                                                            nodalNRed_);
    if (!ok) {
        cudaSolver_.reset();
        return false;
    }
    if (verb_ >= 1) {
        std::cout << "JoSIM: Initialized CUDA Schur-Complement Nodal Solver (cuSolverRF, N = " << N
                  << " -> N_red = " << nRed << ", nnz(L+U) = " << (lnz + unz) << ", window W = " << windowSize_
                  << ")\n";
    }
    return true;
#else
    (void) mObj;
    return false;
#endif
}

void Simulation::factorize_lu(Matrix& mObj) {
#ifdef SLU
    lu.create_matrix(mObj.rp.size() - 1, mObj.nz, mObj.ci, mObj.rp);
    lu.factorize();
#else
    if (usePartitions_) {
        const int64_t nParts = static_cast<int64_t>(partitions_.size());
#ifdef _OPENMP
        if ((parallel_ || gpu_) && nParts >= 4 && b_.size() >= 8192) {
            const int nThreads = std::min<int>(32, std::min<int>(omp_get_max_threads(), static_cast<int>(nParts)));
#pragma omp parallel for schedule(static) num_threads(nThreads)
            for (int64_t p = 0; p < nParts; ++p) {
                auto&   part = partitions_[p];
                int64_t ok   = klu_l_defaults(&part.common);
                assert(ok);
                (void) ok;
                if (gpu_ || mcRuns_ > 1) {
                    part.common.btf   = 0;
                    part.common.scale = 0;
                }
                part.symbolic = klu_l_analyze(part.n, &part.rp.front(), &part.ci.front(), &part.common);
                part.numeric  = klu_l_factor(
                        &part.rp.front(), &part.ci.front(), &part.nz.front(), part.symbolic, &part.common);
            }
            return;
        }
#endif
        for (int64_t p = 0; p < nParts; ++p) {
            auto&   part = partitions_[p];
            int64_t ok   = klu_l_defaults(&part.common);
            assert(ok);
            (void) ok;
            if (gpu_ || mcRuns_ > 1) {
                part.common.btf   = 0;
                part.common.scale = 0;
            }
            part.symbolic = klu_l_analyze(part.n, &part.rp.front(), &part.ci.front(), &part.common);
            part.numeric
                    = klu_l_factor(&part.rp.front(), &part.ci.front(), &part.nz.front(), part.symbolic, &part.common);
        }
    } else {
        bool needsMnaStartup = loadStateFile_.has_value() || saveStateFile_.has_value() || hasJJThermalNoise_
                               || hasResistorThermalNoise_ || (correctorIter_ > 0);
        if (!needsMnaStartup && startup_) {
            for (const auto& jj : jjs_) {
                if (jj.model_.phiOff() != 0.0) {
                    needsMnaStartup = true;
                    break;
                }
            }
            if (!needsMnaStartup) {
                for (auto& src : mObj.sourcegen) {
                    if (src.value(-stepSize_) != 0.0 || src.value(0.0) != 0.0) {
                        needsMnaStartup = true;
                        break;
                    }
                }
            }
        }
        if (nodal_ && !needsMnaStartup) {
#ifdef JOSIM_CUDA
            if (gpu_ && gpuMode_ == 4 && setup_gpu_nodal(mObj)) { return; }
#endif
            if (!gpu_ && setup_cpu_nodal(mObj)) { return; }
        }
        simOK_ = klu_l_defaults(&Common_);
        assert(simOK_);
        int64_t       maxRowDeg = 0;
        const int64_t nRows     = static_cast<int64_t>(mObj.rp.size()) - 1;
        for (int64_t r = 0; r < nRows; ++r) {
            maxRowDeg = std::max<int64_t>(maxRowDeg, mObj.rp[r + 1] - mObj.rp[r]);
        }
        if (gpu_ && (gpuMode_ == 3 || (gpuMode_ == 1 && maxRowDeg <= 32))) {
            Common_.btf   = 0;
            Common_.scale = 0;
        }
        Symbolic_ = klu_l_analyze(nRows, &mObj.rp.front(), &mObj.ci.front(), &Common_);
        Numeric_  = klu_l_factor(&mObj.rp.front(), &mObj.ci.front(), &mObj.nz.front(), Symbolic_, &Common_);
        if (gpu_ && Common_.btf == 0 && (!Numeric_ || Common_.status != KLU_OK)) {
            if (Numeric_) { klu_l_free_numeric(&Numeric_, &Common_); }
            if (Symbolic_) { klu_l_free_symbolic(&Symbolic_, &Common_); }
            klu_l_defaults(&Common_);
            Symbolic_ = klu_l_analyze(nRows, &mObj.rp.front(), &mObj.ci.front(), &Common_);
            Numeric_  = klu_l_factor(&mObj.rp.front(), &mObj.ci.front(), &mObj.nz.front(), Symbolic_, &Common_);
        }
        // A singular or failed factorization is an error, not a silent null solver (upstream 3.0).
        if (!Symbolic_ || !Numeric_) { solver_failure(Common_); }
    }
#endif
}

void Simulation::refactor_lu(Matrix& mObj) {
    cosimLuChanged_ = true;
#ifdef SLU
    lu.factorize(true);
#else
    if (usePartitions_) {
        const int64_t nParts = static_cast<int64_t>(partitions_.size());
#ifdef _OPENMP
        if ((parallel_ || gpu_) && nParts >= 4 && b_.size() >= 8192) {
            const int nThreads = std::min<int>(32, std::min<int>(omp_get_max_threads(), static_cast<int>(nParts)));
#pragma omp parallel for schedule(static) num_threads(nThreads)
            for (int64_t p = 0; p < nParts; ++p) {
                auto& part = partitions_[p];
                if (!part.needsLU) { continue; }
                int64_t ok = klu_l_refactor(&part.rp.front(),
                                            &part.ci.front(),
                                            &part.nz.front(),
                                            part.symbolic,
                                            part.numeric,
                                            &part.common);
                if (!ok) {
                    klu_l_free_numeric(&part.numeric, &part.common);
                    part.numeric = klu_l_factor(
                            &part.rp.front(), &part.ci.front(), &part.nz.front(), part.symbolic, &part.common);
                }
                part.needsLU = false;
            }
            return;
        }
#endif
        for (int64_t p = 0; p < nParts; ++p) {
            auto& part = partitions_[p];
            if (!part.needsLU) { continue; }
            int64_t ok = klu_l_refactor(
                    &part.rp.front(), &part.ci.front(), &part.nz.front(), part.symbolic, part.numeric, &part.common);
            if (!ok) {
                klu_l_free_numeric(&part.numeric, &part.common);
                part.numeric = klu_l_factor(
                        &part.rp.front(), &part.ci.front(), &part.nz.front(), part.symbolic, &part.common);
            }
            part.needsLU = false;
        }
    } else {
        simOK_ = klu_l_refactor(&mObj.rp.front(), &mObj.ci.front(), &mObj.nz.front(), Symbolic_, Numeric_, &Common_);
        if (!simOK_) {
            klu_l_free_numeric(&Numeric_, &Common_);
            Numeric_ = klu_l_factor(&mObj.rp.front(), &mObj.ci.front(), &mObj.nz.front(), Symbolic_, &Common_);
        }
    }
#endif
}

void Simulation::solve_lu(Matrix& mObj) {
#ifdef SLU
    std::copy(b_.begin(), b_.end(), x_.begin());
    lu.solve(x_);
#else
    if (usePartitions_) {
        const int64_t nParts = static_cast<int64_t>(partitions_.size());
        bool          anyErr = false;
#ifdef _OPENMP
        if ((parallel_ || gpu_) && nParts >= 4 && b_.size() >= 8192) {
            const int nThreads = std::min<int>(32, std::min<int>(omp_get_max_threads(), static_cast<int>(nParts)));
#pragma omp parallel for schedule(static) num_threads(nThreads) reduction(|| : anyErr)
            for (int64_t p = 0; p < nParts; ++p) {
                auto& part = partitions_[p];
                for (int64_t i = 0; i < part.n; ++i) { part.xLocal[i] = b_[part.globalRows[i]]; }
                int64_t ok = klu_l_tsolve(part.symbolic, part.numeric, part.n, 1, part.xLocal.data(), &part.common);
                if (!ok) { anyErr = true; }
                for (int64_t i = 0; i < part.n; ++i) { x_[part.globalRows[i]] = part.xLocal[i]; }
            }
            if (anyErr) { Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR); }
            return;
        }
#endif
        for (int64_t p = 0; p < nParts; ++p) {
            auto& part = partitions_[p];
            for (int64_t i = 0; i < part.n; ++i) { part.xLocal[i] = b_[part.globalRows[i]]; }
            int64_t ok = klu_l_tsolve(part.symbolic, part.numeric, part.n, 1, part.xLocal.data(), &part.common);
            if (!ok) { Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR); }
            for (int64_t i = 0; i < part.n; ++i) { x_[part.globalRows[i]] = part.xLocal[i]; }
        }
    } else {
        std::copy(b_.begin(), b_.end(), x_.begin());
        simOK_ = klu_l_tsolve(Symbolic_, Numeric_, mObj.rp.size() - 1, 1, &x_.front(), &Common_);
        if (!simOK_) { Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR); }
    }
#endif
}

void Simulation::free_lu() {
#ifdef SLU
    lu.free();
#else
#ifdef JOSIM_CUDA
    cudaSolver_.reset();
#endif
    if (SymbolicRed_) {
        klu_l_free_symbolic(&SymbolicRed_, &CommonRed_);
        SymbolicRed_ = nullptr;
    }
    if (NumericRed_) {
        klu_l_free_numeric(&NumericRed_, &CommonRed_);
        NumericRed_ = nullptr;
    }
    if (useNodalPartitions_) {
        for (auto& part : nodalPartitions_) {
            if (part.symbolic) { klu_l_free_symbolic(&part.symbolic, &part.common); }
            if (part.numeric) { klu_l_free_numeric(&part.numeric, &part.common); }
        }
        nodalPartitions_.clear();
        useNodalPartitions_ = false;
    }
    nodalActive_ = false;
    if (usePartitions_) {
        for (auto& part : partitions_) {
            if (part.symbolic) { klu_l_free_symbolic(&part.symbolic, &part.common); }
            if (part.numeric) { klu_l_free_numeric(&part.numeric, &part.common); }
        }
        partitions_.clear();
        usePartitions_ = false;
    } else {
        if (Symbolic_) {
            klu_l_free_symbolic(&Symbolic_, &Common_);
            Symbolic_ = nullptr;
        }
        if (Numeric_) {
            klu_l_free_numeric(&Numeric_, &Common_);
            Numeric_ = nullptr;
        }
    }
#endif
}

void Simulation::expand_margin_targets(Input& iObj, const Matrix& mObj) {
    if ((!iObj.argMargins && !iObj.argSens) || !iObj.marginTargets.empty()) { return; }
    if (iObj.argMargins && iObj.marginSpecs.empty()) {
        MarginSpec defSpec;
        defSpec.targets = {"@DEFAULT"};
        defSpec.minVal  = 0.5;
        defSpec.maxVal  = 1.5;
        defSpec.stepVal = 0.05;
        defSpec.numPts  = 21;
        iObj.marginSpecs.push_back(defSpec);
    }
    if (iObj.argSens && iObj.sensSpecs.empty()) {
        SensSpec defSens;
        defSens.targets = {"@DEVICES"};
        defSens.delta   = 0.05;
        iObj.sensSpecs.push_back(defSens);
    }

    struct BuildSpec {
        std::vector<std::string> targets;
        double                   minVal         = 0.5;
        double                   maxVal         = 1.5;
        int64_t                  numPts         = 21;
        bool                     hasStep        = false;
        double                   stepVal        = 0.05;
        double                   delta          = 0.05;
        bool                     threePointOnly = false;
    };

    const double defaultSensDelta = iObj.sensSpecs.empty() ? 0.05 : iObj.sensSpecs.front().delta;
    std::vector<BuildSpec> buildSpecs;
    if (iObj.argMargins) {
        for (const auto& sp : iObj.marginSpecs) {
            BuildSpec bs;
            bs.targets        = sp.targets.empty() ? std::vector<std::string>{"@DEFAULT"} : sp.targets;
            bs.minVal         = sp.minVal;
            bs.maxVal         = sp.maxVal;
            bs.numPts         = sp.numPts;
            bs.hasStep        = sp.hasStep;
            bs.stepVal        = sp.stepVal;
            bs.delta          = defaultSensDelta;
            bs.threePointOnly = false;
            buildSpecs.push_back(std::move(bs));
        }
    }
    if (iObj.argSens) {
        for (const auto& ss : iObj.sensSpecs) {
            BuildSpec bs;
            bs.targets        = ss.targets.empty() ? std::vector<std::string>{"@DEVICES"} : ss.targets;
            bs.minVal         = ss.minVal;
            bs.maxVal         = ss.maxVal;
            bs.numPts         = ss.numPts;
            bs.hasStep        = ss.hasStep;
            bs.stepVal        = ss.stepVal;
            bs.delta          = ss.delta;
            bs.threePointOnly = !(ss.center || iObj.argMargins);
            buildSpecs.push_back(std::move(bs));
        }
    }

    auto glob_match = [](const std::string& str, const std::string& pat) -> bool {
        size_t s = 0, p = 0, starIdx = std::string::npos, matchIdx = 0;
        while (s < str.size()) {
            if (p < pat.size() && (pat[p] == '?' || pat[p] == str[s])) {
                ++s;
                ++p;
            } else if (p < pat.size() && pat[p] == '*') {
                starIdx  = p++;
                matchIdx = s;
            } else if (starIdx != std::string::npos) {
                p = starIdx + 1;
                s = ++matchIdx;
            } else {
                return false;
            }
        }
        while (p < pat.size() && pat[p] == '*') { ++p; }
        return p == pat.size();
    };

    auto match_single_label = [&](const std::string& label, const std::string& pat) -> bool {
        if (pat.find('|') != std::string::npos) { return glob_match(label, pat); }
        if (glob_match(label, pat)) { return true; }
        const size_t pipePos = label.find('|');
        if (pipePos != std::string::npos) {
            if (glob_match(label.substr(0, pipePos), pat)) { return true; }
            if (glob_match(label.substr(pipePos + 1), pat)) { return true; }
        }
        return false;
    };

    auto is_bias_name = [](const std::string& label) -> bool {
        const size_t      pipePos = label.find('|');
        const std::string leaf    = (pipePos != std::string::npos) ? label.substr(0, pipePos) : label;
        return (leaf.rfind("IB", 0) == 0 || leaf.rfind("VB", 0) == 0 || leaf.rfind("VBIAS", 0) == 0
                || leaf.rfind("IBIAS", 0) == 0 || leaf.rfind("VDD", 0) == 0 || leaf.rfind("VCC", 0) == 0
                || leaf.rfind("ISS", 0) == 0 || label.find("BIAS") != std::string::npos);
    };

    auto src_max_amp = [&](size_t srcIdx) -> double {
        if (srcIdx >= mObj.sourcegen.size()) { return 0.0; }
        const auto& amps = mObj.sourcegen[srcIdx].ampValues();
        double      best = 0.0;
        for (double a : amps) {
            if (std::abs(a) > std::abs(best)) { best = a; }
        }
        return best;
    };

    auto bias_waveform_rule = [&](size_t srcIdx) -> const char* {
        if (srcIdx >= mObj.sourcegen.size()) { return nullptr; }
        return mObj.sourcegen[srcIdx].bias_rule();
    };

    std::vector<uint8_t> csIsBias(mObj.components.currentsources.size(), 0);
    std::vector<uint8_t> vsIsBias(vsources_.size(), 0);
    bool                 anyBiasMatched = false;
    for (size_t idx = 0; idx < mObj.components.currentsources.size(); ++idx) {
        const auto& lbl = mObj.components.currentsources[idx].netlistInfo.label_;
        if (is_bias_name(lbl) || bias_waveform_rule(mObj.components.currentsources[idx].sourceIndex_) != nullptr) {
            csIsBias[idx]  = 1;
            anyBiasMatched = true;
        }
    }
    for (size_t idx = 0; idx < vsources_.size(); ++idx) {
        const auto& lbl = vsources_[idx].netlistInfo.label_;
        if (is_bias_name(lbl) || bias_waveform_rule(vsources_[idx].sourceIndex_) != nullptr) {
            vsIsBias[idx]  = 1;
            anyBiasMatched = true;
        }
    }
    if (!anyBiasMatched) {
        std::fill(csIsBias.begin(), csIsBias.end(), 1);
        std::fill(vsIsBias.begin(), vsIsBias.end(), 1);
    }

    auto build_points = [&](const BuildSpec& sp,
                            size_t&          outMinusIdx,
                            size_t&          outPlusIdx) -> std::pair<std::vector<double>, size_t> {
        std::vector<double> pts;
        const double        d      = std::clamp(sp.delta, 1e-4, 0.5);
        const double        vMinus = std::max(0.01, 1.0 - d);
        const double        vPlus  = 1.0 + d;

        if (sp.threePointOnly) {
            pts         = {vMinus, 1.0, vPlus};
            outMinusIdx = 0;
            outPlusIdx  = 2;
            return {pts, 1};
        }

        if (sp.hasStep && sp.stepVal > 0.0) {
            const double st = (sp.maxVal >= sp.minVal) ? std::abs(sp.stepVal) : -std::abs(sp.stepVal);
            for (int64_t i = 0; i < 100000; ++i) {
                double v = sp.minVal + static_cast<double>(i) * st;
                if ((st > 0.0 && v > sp.maxVal + 1e-12 * std::abs(st))
                    || (st < 0.0 && v < sp.maxVal - 1e-12 * std::abs(st))) {
                    break;
                }
                if (std::abs(v - 1.0) < 1e-6) { v = 1.0; }
                pts.push_back(v);
            }
        } else {
            const int64_t nPts = std::max<int64_t>(3, sp.numPts);
            pts.reserve(static_cast<size_t>(nPts + 1));
            for (int64_t i = 0; i < nPts; ++i) {
                double v = (i == nPts - 1) ? sp.maxVal
                                           : (sp.minVal + (sp.maxVal - sp.minVal) * static_cast<double>(i)
                                                                  / static_cast<double>(nPts - 1));
                if (std::abs(v - 1.0) < 1e-6) { v = 1.0; }
                pts.push_back(v);
            }
        }
        if (iObj.argSens) {
            auto ensure_pt = [&](double targetVal) {
                for (double& x : pts) {
                    if (std::abs(x - targetVal) < 1e-5) {
                        x = targetVal;
                        return;
                    }
                }
                pts.push_back(targetVal);
            };
            ensure_pt(vMinus);
            ensure_pt(vPlus);
        }
        std::sort(pts.begin(), pts.end());
        size_t nomIdx = SIZE_MAX;
        for (size_t i = 0; i < pts.size(); ++i) {
            if (std::abs(pts[i] - 1.0) < 1e-6) {
                pts[i] = 1.0;
                nomIdx = i;
                break;
            }
        }
        if (nomIdx == SIZE_MAX) {
            auto it = std::lower_bound(pts.begin(), pts.end(), 1.0);
            nomIdx  = static_cast<size_t>(std::distance(pts.begin(), it));
            pts.insert(it, 1.0);
        }
        outMinusIdx = (nomIdx > 0) ? (nomIdx - 1) : nomIdx;
        outPlusIdx  = (nomIdx + 1 < pts.size()) ? (nomIdx + 1) : nomIdx;
        double bestMinusErr = 1e30, bestPlusErr = 1e30;
        for (size_t i = 0; i < pts.size(); ++i) {
            if (i < nomIdx && std::abs(pts[i] - vMinus) < bestMinusErr) {
                bestMinusErr = std::abs(pts[i] - vMinus);
                outMinusIdx  = i;
            }
            if (i > nomIdx && std::abs(pts[i] - vPlus) < bestPlusErr) {
                bestPlusErr = std::abs(pts[i] - vPlus);
                outPlusIdx  = i;
            }
        }
        return {pts, nomIdx};
    };

    std::unordered_set<std::string> seenTargets;
    auto add_target = [&](const std::string& tgt,
                          const std::string& cat,
                          const std::string& dispName,
                          double             nomVal,
                          const BuildSpec&   sp) {
        if (tgt.empty() || seenTargets.count(tgt) > 0) { return; }
        seenTargets.insert(tgt);
        size_t minusIdx = 0, plusIdx = 0;
        auto [pts, nomIdx] = build_points(sp, minusIdx, plusIdx);
        MarginTarget mt;
        mt.target        = tgt;
        mt.category      = cat;
        mt.displayName   = dispName.empty() ? tgt : dispName;
        mt.nominalValue  = nomVal;
        mt.values        = std::move(pts);
        mt.nomPointIdx   = nomIdx;
        mt.minusPointIdx = minusIdx;
        mt.plusPointIdx  = plusIdx;
        mt.delta         = sp.delta;
        iObj.marginTargets.push_back(std::move(mt));
    };

    for (const auto& sp : buildSpecs) {
        std::vector<std::string> rawItems = sp.targets.empty()
                                                    ? std::vector<std::string>{"@DEFAULT"}
                                                    : sp.targets;

        for (const std::string& item : rawItems) {
            const size_t      pipePos   = item.find('|');
            const bool        hasSubPat = (pipePos != std::string::npos);
            const std::string baseTgt   = hasSubPat ? item.substr(0, pipePos) : item;
            const std::string subPat    = hasSubPat ? item.substr(pipePos + 1) : "";
            const std::string sfx       = hasSubPat ? ("|" + subPat) : "";

            auto in_subckt = [&](const std::string& label) -> bool {
                if (!hasSubPat) { return true; }
                const size_t p = label.find('|');
                if (p == std::string::npos) { return false; }
                return glob_match(label.substr(p + 1), subPat);
            };

            auto has_any_in_subckt = [&](const auto& vec, auto get_label) -> bool {
                for (const auto& el : vec) {
                    if (in_subckt(get_label(el))) { return true; }
                }
                return false;
            };

            if (baseTgt == "@DEFAULT" || baseTgt == "@CATS" || baseTgt == "@DEFAULT_IC" || baseTgt == "@CATS_IC") {
                const bool useIcOnly = (baseTgt == "@DEFAULT_IC" || baseTgt == "@CATS_IC");
                bool       hasBiasInSub = false;
                for (size_t i = 0; i < mObj.components.currentsources.size(); ++i) {
                    if (csIsBias[i] && in_subckt(mObj.components.currentsources[i].netlistInfo.label_)) {
                        hasBiasInSub = true;
                        break;
                    }
                }
                for (size_t i = 0; !hasBiasInSub && i < vsources_.size(); ++i) {
                    if (vsIsBias[i] && in_subckt(vsources_[i].netlistInfo.label_)) {
                        hasBiasInSub = true;
                        break;
                    }
                }
                if (hasBiasInSub) { add_target("@BIAS" + sfx, "GLOBAL", "@BIAS" + sfx, 1.0, sp); }
                if (has_any_in_subckt(jjs_, [](const JJ& d) { return d.netlistInfo.label_; })) {
                    const std::string jjCat = useIcOnly ? ("@JJ_IC" + sfx) : ("@JJ" + sfx);
                    add_target(jjCat, "GLOBAL", jjCat, 1.0, sp);
                }
                if (has_any_in_subckt(inductors_, [](const Inductor& d) { return d.netlistInfo.label_; })) {
                    add_target("@IND" + sfx, "GLOBAL", "@IND" + sfx, 1.0, sp);
                }
                if (has_any_in_subckt(resistors_, [](const Resistor& d) { return d.netlistInfo.label_; })) {
                    add_target("@RES" + sfx, "GLOBAL", "@RES" + sfx, 1.0, sp);
                }
                if (has_any_in_subckt(capacitors_, [](const Capacitor& d) { return d.netlistInfo.label_; })) {
                    add_target("@CAP" + sfx, "GLOBAL", "@CAP" + sfx, 1.0, sp);
                }
                if (has_any_in_subckt(nanowires_, [](const Nanowire& d) { return d.netlistInfo.label_; })) {
                    add_target("@NW" + sfx, "GLOBAL", "@NW" + sfx, 1.0, sp);
                }
            } else if (baseTgt == "@DEVICES" || baseTgt == "@ALL_DEVS" || baseTgt == "@CELL"
                       || baseTgt == "@DEVICES_IC" || baseTgt == "@ALL_DEVS_IC" || baseTgt == "@CELL_IC"
                       || baseTgt == "@BIASES" || baseTgt == "@JJS" || baseTgt == "@JJS_IC" || baseTgt == "@JJ_IC"
                       || baseTgt == "@INDS" || baseTgt == "@RESS" || baseTgt == "@CAPS"
                       || baseTgt == "@NWS" || baseTgt == "@NANOWIRES" || baseTgt == "@NTRONS") {
                const bool incAll
                        = (baseTgt == "@DEVICES" || baseTgt == "@ALL_DEVS" || baseTgt == "@CELL"
                           || baseTgt == "@DEVICES_IC" || baseTgt == "@ALL_DEVS_IC" || baseTgt == "@CELL_IC");
                const bool useIcOnly
                        = (baseTgt == "@DEVICES_IC" || baseTgt == "@ALL_DEVS_IC" || baseTgt == "@CELL_IC"
                           || baseTgt == "@JJS_IC" || baseTgt == "@JJ_IC");
                if (baseTgt == "@JJ_IC") {
                    add_target("@JJ_IC" + sfx, "GLOBAL", "@JJ_IC" + sfx, 1.0, sp);
                    if (iObj.argSens) {
                        for (const auto& jj : jjs_) {
                            const auto& lbl = jj.netlistInfo.label_;
                            if (in_subckt(lbl)) {
                                const std::string disp = (seenTargets.count(lbl) > 0) ? (lbl + "(IC)") : lbl;
                                add_target("IC:" + lbl, "JJ_IC", disp, jj.model_.ic(), sp);
                            }
                        }
                    }
                    continue;
                }
                if (incAll || baseTgt == "@BIASES") {
                    for (size_t i = 0; i < mObj.components.currentsources.size(); ++i) {
                        const auto& lbl = mObj.components.currentsources[i].netlistInfo.label_;
                        if (csIsBias[i] && in_subckt(lbl)) {
                            add_target(lbl, "BIAS", lbl, src_max_amp(mObj.components.currentsources[i].sourceIndex_), sp);
                        }
                    }
                    for (size_t i = 0; i < vsources_.size(); ++i) {
                        const auto& lbl = vsources_[i].netlistInfo.label_;
                        if (vsIsBias[i] && in_subckt(lbl)) {
                            add_target(lbl, "BIAS", lbl, src_max_amp(vsources_[i].sourceIndex_), sp);
                        }
                    }
                }
                if (incAll || baseTgt == "@JJS" || baseTgt == "@JJS_IC") {
                    for (const auto& jj : jjs_) {
                        const auto& lbl = jj.netlistInfo.label_;
                        if (in_subckt(lbl)) {
                            if (useIcOnly) {
                                const std::string disp = (seenTargets.count(lbl) > 0) ? (lbl + "(IC)") : lbl;
                                add_target("IC:" + lbl, "JJ_IC", disp, jj.model_.ic(), sp);
                            } else {
                                add_target(lbl, "JJ", lbl, jj.area_, sp);
                            }
                        }
                    }
                }
                if (incAll || baseTgt == "@INDS") {
                    for (const auto& ind : inductors_) {
                        const auto& lbl = ind.netlistInfo.label_;
                        if (in_subckt(lbl)) { add_target(lbl, "IND", lbl, ind.netlistInfo.value_, sp); }
                    }
                }
                if (incAll || baseTgt == "@RESS") {
                    for (const auto& res : resistors_) {
                        const auto& lbl = res.netlistInfo.label_;
                        if (in_subckt(lbl)) { add_target(lbl, "RES", lbl, res.netlistInfo.value_, sp); }
                    }
                }
                if (incAll || baseTgt == "@CAPS") {
                    for (const auto& cap : capacitors_) {
                        const auto& lbl = cap.netlistInfo.label_;
                        if (in_subckt(lbl)) { add_target(lbl, "CAP", lbl, cap.netlistInfo.value_, sp); }
                    }
                }
                if (incAll || baseTgt == "@NWS" || baseTgt == "@NANOWIRES" || baseTgt == "@NTRONS") {
                    for (const auto& nw : nanowires_) {
                        const auto& lbl = nw.netlistInfo.label_;
                        if (in_subckt(lbl)) { add_target(lbl, "NW", lbl, nw.area_, sp); }
                    }
                }
            } else if (baseTgt == "@SUBCKTS" || baseTgt == "@CELLS") {
                std::vector<std::string>        subNames;
                std::unordered_set<std::string> seenSubs;
                auto collect_sub = [&](const std::string& label) {
                    const size_t p = label.find('|');
                    if (p == std::string::npos) { return; }
                    const std::string sName = label.substr(p + 1);
                    if (hasSubPat && !glob_match(sName, subPat)) { return; }
                    if (seenSubs.insert(sName).second) { subNames.push_back(sName); }
                };
                for (const auto& jj : jjs_) { collect_sub(jj.netlistInfo.label_); }
                for (const auto& ind : inductors_) { collect_sub(ind.netlistInfo.label_); }
                for (const auto& res : resistors_) { collect_sub(res.netlistInfo.label_); }
                for (const auto& nw : nanowires_) { collect_sub(nw.netlistInfo.label_); }
                for (const auto& cs : mObj.components.currentsources) { collect_sub(cs.netlistInfo.label_); }
                for (const auto& sName : subNames) {
                    add_target("*|" + sName, "SUBCKT", sName, 1.0, sp);
                }
            } else if (!baseTgt.empty() && baseTgt.front() == '@') {
                add_target(item, "GLOBAL", item, 1.0, sp);
            } else {
                std::string cat    = "GROUP";
                double      nomVal = 1.0;
                bool        found  = false;
                if (item.rfind("IC:", 0) == 0) {
                    const std::string jjPat = item.substr(3);
                    for (size_t i = 0; !found && i < jjs_.size(); ++i) {
                        if (match_single_label(jjs_[i].netlistInfo.label_, jjPat)) {
                            cat    = "JJ_IC";
                            nomVal = jjs_[i].model_.ic();
                            found  = true;
                        }
                    }
                    add_target(item, cat, jjPat, nomVal, sp);
                    continue;
                }
                if (item.rfind("PARAM:", 0) != 0) {
                    for (const auto& cs : mObj.components.currentsources) {
                        if (match_single_label(cs.netlistInfo.label_, item)) {
                            cat    = is_bias_name(cs.netlistInfo.label_) ? "BIAS" : "ISRC";
                            nomVal = src_max_amp(cs.sourceIndex_);
                            found  = true;
                            break;
                        }
                    }
                    for (size_t i = 0; !found && i < vsources_.size(); ++i) {
                        if (match_single_label(vsources_[i].netlistInfo.label_, item)) {
                            cat    = is_bias_name(vsources_[i].netlistInfo.label_) ? "BIAS" : "VSRC";
                            nomVal = src_max_amp(vsources_[i].sourceIndex_);
                            found  = true;
                        }
                    }
                    for (size_t i = 0; !found && i < psources_.size(); ++i) {
                        if (match_single_label(psources_[i].netlistInfo.label_, item)) {
                            cat    = "PSRC";
                            nomVal = src_max_amp(psources_[i].sourceIndex_);
                            found  = true;
                        }
                    }
                    for (size_t i = 0; !found && i < jjs_.size(); ++i) {
                        if (match_single_label(jjs_[i].netlistInfo.label_, item)) {
                            cat    = "JJ";
                            nomVal = jjs_[i].area_;
                            found  = true;
                        }
                    }
                    for (size_t i = 0; !found && i < inductors_.size(); ++i) {
                        if (match_single_label(inductors_[i].netlistInfo.label_, item)) {
                            cat    = "IND";
                            nomVal = inductors_[i].netlistInfo.value_;
                            found  = true;
                        }
                    }
                    for (size_t i = 0; !found && i < resistors_.size(); ++i) {
                        if (match_single_label(resistors_[i].netlistInfo.label_, item)) {
                            cat    = "RES";
                            nomVal = resistors_[i].netlistInfo.value_;
                            found  = true;
                        }
                    }
                    for (size_t i = 0; !found && i < capacitors_.size(); ++i) {
                        if (match_single_label(capacitors_[i].netlistInfo.label_, item)) {
                            cat    = "CAP";
                            nomVal = capacitors_[i].netlistInfo.value_;
                            found  = true;
                        }
                    }
                    for (size_t i = 0; !found && i < nanowires_.size(); ++i) {
                        if (match_single_label(nanowires_[i].netlistInfo.label_, item)) {
                            cat    = "NW";
                            nomVal = nanowires_[i].area_;
                            found  = true;
                        }
                    }
                }
                if (!found) {
                    const std::string pLookup = (item.rfind("PARAM:", 0) == 0) ? item.substr(6) : item;
                    for (const auto& kv : iObj.parameters) {
                        std::string pName = kv.first.name();
                        std::transform(pName.begin(), pName.end(), pName.begin(), ::toupper);
                        if (glob_match(pName, pLookup)) {
                            cat    = "PARAM";
                            nomVal = kv.second.get_value().value_or(1.0);
                            break;
                        }
                    }
                }
                add_target(item, cat, item, nomVal, sp);
            }
        }
    }

    int64_t nextTrialIdx = 1; // Trial 0 is shared nominal (1.0) across all margin targets
    for (auto& mt : iObj.marginTargets) {
        mt.trialIndices.resize(mt.values.size(), 0);
        for (size_t i = 0; i < mt.values.size(); ++i) {
            if (i == mt.nomPointIdx) {
                mt.trialIndices[i] = 0;
            } else {
                mt.trialIndices[i] = nextTrialIdx++;
            }
        }
    }
    iObj.argMcRuns = std::max<int64_t>(2, nextTrialIdx);
}

void Simulation::compute_trial_scales(Matrix& mObj, std::vector<TrialDeviceScales>& outScales) {
    const int64_t B = mcRuns_;
    outScales.resize(static_cast<size_t>(B));
    for (int64_t b = 0; b < B; ++b) {
        auto& ts = outScales[b];
        ts.indScale.assign(inductors_.size(), 1.0);
        ts.resScale.assign(resistors_.size(), 1.0);
        ts.capScale.assign(capacitors_.size(), 1.0);
        ts.jjScale.assign(jjs_.size(), 1.0);
        ts.jjIcScale.assign(jjs_.size(), 1.0);
        ts.nwScale.assign(nanowires_.size(), 1.0);
        ts.vsScale.assign(vsources_.size(), 1.0);
        ts.psScale.assign(psources_.size(), 1.0);
        ts.csScale.assign(mObj.components.currentsources.size(), 1.0);
    }

    const bool isSweep   = (input_ != nullptr && input_->argSweep && !input_->sweeps.empty());
    const bool isMargins = (input_ != nullptr && (input_->argMargins || input_->argSens)
                            && !input_->marginTargets.empty());
    if (!isSweep && !isMargins) {
        for (int64_t b = 1; b < B; ++b) {
            auto&           ts = outScales[b];
            std::mt19937_64 rng(Rng::base_seed() + static_cast<uint64_t>(b) * 0x9E3779B97F4A7C15ULL);
            for (size_t lIdx = 0; lIdx < inductors_.size(); ++lIdx) {
                const auto&  ind   = inductors_[lIdx];
                const double baseL = ind.netlistInfo.value_;
                const double L     = mObj.spread.spread_value_rng(ind.nominalValue_, Spread::IND, ind.spread_, rng);
                ts.indScale[lIdx]  = (std::abs(baseL) > 1e-30) ? (L / baseL) : 1.0;
            }
            for (size_t rIdx = 0; rIdx < resistors_.size(); ++rIdx) {
                const auto&  res   = resistors_[rIdx];
                const double baseR = res.netlistInfo.value_;
                const double R     = mObj.spread.spread_value_rng(res.nominalValue_, Spread::RES, res.spread_, rng);
                ts.resScale[rIdx]  = (std::abs(baseR) > 1e-30) ? (R / baseR) : 1.0;
            }
            for (size_t cIdx = 0; cIdx < capacitors_.size(); ++cIdx) {
                const auto&  cap   = capacitors_[cIdx];
                const double baseC = cap.netlistInfo.value_;
                const double C     = mObj.spread.spread_value_rng(cap.nominalValue_, Spread::CAP, cap.spread_, rng);
                ts.capScale[cIdx]  = (std::abs(baseC) > 1e-30) ? (C / baseC) : 1.0;
            }
            for (size_t jIdx = 0; jIdx < jjs_.size(); ++jIdx) {
                const auto&  jj   = jjs_[jIdx];
                const double area = mObj.spread.spread_value_rng(jj.nominalArea_, Spread::JJ, jj.spread_, rng);
                ts.jjScale[jIdx]  = (std::abs(jj.area_) > 1e-30) ? (area / jj.area_) : area;
            }
            for (size_t nIdx = 0; nIdx < nanowires_.size(); ++nIdx) {
                const auto&  nw   = nanowires_[nIdx];
                const double area = mObj.spread.spread_value_rng(nw.nominalArea_, Spread::JJ, nw.spread_, rng);
                ts.nwScale[nIdx]  = (std::abs(nw.area_) > 1e-30) ? (area / nw.area_) : area;
            }
        }
        return;
    }

    auto glob_match = [](const std::string& str, const std::string& pat) -> bool {
        size_t s = 0, p = 0, starIdx = std::string::npos, matchIdx = 0;
        while (s < str.size()) {
            if (p < pat.size() && (pat[p] == '?' || pat[p] == str[s])) {
                ++s;
                ++p;
            } else if (p < pat.size() && pat[p] == '*') {
                starIdx  = p++;
                matchIdx = s;
            } else if (starIdx != std::string::npos) {
                p = starIdx + 1;
                s = ++matchIdx;
            } else {
                return false;
            }
        }
        while (p < pat.size() && pat[p] == '*') { ++p; }
        return p == pat.size();
    };

    auto match_single_label = [&](const std::string& label, const std::string& pat) -> bool {
        if (pat.find('|') != std::string::npos) { return glob_match(label, pat); }
        if (glob_match(label, pat)) { return true; }
        const size_t pipePos = label.find('|');
        if (pipePos != std::string::npos) {
            if (glob_match(label.substr(0, pipePos), pat)) { return true; }
            if (glob_match(label.substr(pipePos + 1), pat)) { return true; }
        }
        return false;
    };

    auto match_label = [&](const std::string& label, const std::string& patList) -> bool {
        if (patList.find(',') == std::string::npos) { return match_single_label(label, patList); }
        size_t pos = 0;
        while (pos < patList.size()) {
            size_t next = patList.find(',', pos);
            if (next == std::string::npos) { next = patList.size(); }
            if (next > pos) {
                const std::string item = patList.substr(pos, next - pos);
                if (match_single_label(label, item)) { return true; }
            }
            pos = next + 1;
        }
        return false;
    };

    auto is_bias_name = [](const std::string& label) -> bool {
        const size_t      pipePos = label.find('|');
        const std::string leaf    = (pipePos != std::string::npos) ? label.substr(0, pipePos) : label;
        return (leaf.rfind("IB", 0) == 0 || leaf.rfind("VB", 0) == 0 || leaf.rfind("VBIAS", 0) == 0
                || leaf.rfind("IBIAS", 0) == 0 || leaf.rfind("VDD", 0) == 0 || leaf.rfind("VCC", 0) == 0
                || leaf.rfind("ISS", 0) == 0 || label.find("BIAS") != std::string::npos);
    };

    auto src_max_amp = [&](size_t srcIdx) -> double {
        if (srcIdx >= mObj.sourcegen.size()) { return 0.0; }
        const auto& amps = mObj.sourcegen[srcIdx].ampValues();
        double      best = 0.0;
        for (double a : amps) {
            if (std::abs(a) > std::abs(best)) { best = a; }
        }
        return best;
    };

    auto bias_waveform_rule = [&](size_t srcIdx) -> const char* {
        if (srcIdx >= mObj.sourcegen.size()) { return nullptr; }
        return mObj.sourcegen[srcIdx].bias_rule();
    };

    std::vector<uint8_t>                             csIsBias(mObj.components.currentsources.size(), 0);
    std::vector<uint8_t>                             vsIsBias(vsources_.size(), 0);
    std::vector<std::pair<std::string, std::string>> biasMatchedLog;
    bool                                             anyBiasMatched = false;
    for (size_t idx = 0; idx < mObj.components.currentsources.size(); ++idx) {
        const auto& lbl = mObj.components.currentsources[idx].netlistInfo.label_;
        if (is_bias_name(lbl)) {
            csIsBias[idx]  = 1;
            anyBiasMatched = true;
            biasMatchedLog.emplace_back(lbl, "name");
        } else if (const char* wRule = bias_waveform_rule(mObj.components.currentsources[idx].sourceIndex_)) {
            csIsBias[idx]  = 1;
            anyBiasMatched = true;
            biasMatchedLog.emplace_back(lbl, wRule);
        }
    }
    for (size_t idx = 0; idx < vsources_.size(); ++idx) {
        const auto& lbl = vsources_[idx].netlistInfo.label_;
        if (is_bias_name(lbl)) {
            vsIsBias[idx]  = 1;
            anyBiasMatched = true;
            biasMatchedLog.emplace_back(lbl, "name");
        } else if (const char* wRule = bias_waveform_rule(vsources_[idx].sourceIndex_)) {
            vsIsBias[idx]  = 1;
            anyBiasMatched = true;
            biasMatchedLog.emplace_back(lbl, wRule);
        }
    }
    if (!anyBiasMatched) {
        std::fill(csIsBias.begin(), csIsBias.end(), 1);
        std::fill(vsIsBias.begin(), vsIsBias.end(), 1);
        for (const auto& cs : mObj.components.currentsources) {
            biasMatchedLog.emplace_back(cs.netlistInfo.label_, "fallback-all");
        }
        for (const auto& vs : vsources_) { biasMatchedLog.emplace_back(vs.netlistInfo.label_, "fallback-all"); }
    }
    if (verb_ >= 1 && !minOut_) {
        bool hasBiasSweep = false;
        for (const auto& sd : input_->sweeps) {
            if (sd.target.rfind("@BIAS", 0) == 0) {
                hasBiasSweep = true;
                break;
            }
        }
        for (const auto& mt : input_->marginTargets) {
            if (mt.target.rfind("@BIAS", 0) == 0) {
                hasBiasSweep = true;
                break;
            }
        }
        if (hasBiasSweep) {
            std::cout << "JoSIM: @BIAS selected " << biasMatchedLog.size() << " source(s): ";
            for (size_t k = 0; k < biasMatchedLog.size(); ++k) {
                if (k > 0) { std::cout << ", "; }
                std::cout << biasMatchedLog[k].first << " (" << biasMatchedLog[k].second << ")";
            }
            std::cout << "\n";
        }
    }

    auto resolve_scale = [](double val, double nominal, bool isRel) -> double {
        if (isRel || std::abs(nominal) <= 1e-30) { return val; }
        if (std::abs(nominal) <= 1e-2 && std::abs(val) >= 0.05 && std::abs(val) <= 5.0
            && std::abs(val) > 20.0 * std::abs(nominal)) {
            return val;
        }
        return val / nominal;
    };

    auto match_single_param = [&](const ParameterName& pn, const std::string& target) -> bool {
        std::string pName = pn.name();
        std::transform(pName.begin(), pName.end(), pName.begin(), ::toupper);
        const size_t sepPos = target.find_first_of("|.");
        if (sepPos != std::string::npos) {
            const std::string subPat  = target.substr(0, sepPos);
            const std::string namePat = target.substr(sepPos + 1);
            std::string       subStr  = pn.subcircuit().value_or("");
            std::transform(subStr.begin(), subStr.end(), subStr.begin(), ::toupper);
            return glob_match(subStr, subPat) && glob_match(pName, namePat);
        }
        return glob_match(pName, target);
    };

    auto match_param_target = [&](const ParameterName& pn, const std::string& targetList) -> bool {
        if (targetList.find(',') == std::string::npos) { return match_single_param(pn, targetList); }
        size_t pos = 0;
        while (pos < targetList.size()) {
            size_t next = targetList.find(',', pos);
            if (next == std::string::npos) { next = targetList.size(); }
            if (next > pos && match_single_param(pn, targetList.substr(pos, next - pos))) { return true; }
            pos = next + 1;
        }
        return false;
    };

    struct TrialPerturb {
        std::string target;
        double      val        = 1.0;
        bool        isRelative = true;
    };

    std::vector<std::pair<size_t, size_t>> trialToMargin;
    if (isMargins) {
        trialToMargin.assign(static_cast<size_t>(B), {SIZE_MAX, 0});
        for (size_t tIdx = 0; tIdx < input_->marginTargets.size(); ++tIdx) {
            const auto& mt = input_->marginTargets[tIdx];
            for (size_t pIdx = 0; pIdx < mt.trialIndices.size(); ++pIdx) {
                const int64_t bIdx = mt.trialIndices[pIdx];
                if (bIdx > 0 && bIdx < B) {
                    trialToMargin[static_cast<size_t>(bIdx)] = {tIdx, pIdx};
                }
            }
        }
    }

    for (int64_t b = 0; b < B; ++b) {
        auto&        ts = outScales[b];
        TrialPerturb perturbs[2];
        size_t       nPerturbs = 0;

        if (isMargins) {
            const auto [tIdx, pIdx] = trialToMargin[static_cast<size_t>(b)];
            if (tIdx != SIZE_MAX) {
                const auto& mt         = input_->marginTargets[tIdx];
                perturbs[0].target     = mt.target;
                perturbs[0].val        = mt.values[pIdx];
                perturbs[0].isRelative = true;
                nPerturbs              = 1;
            }
        } else if (isSweep) {
            if (input_->sweeps.size() == 1) {
                const auto& d0         = input_->sweeps[0];
                perturbs[0].target     = d0.target;
                perturbs[0].val        = d0.values[static_cast<size_t>(b) % d0.values.size()];
                perturbs[0].isRelative = d0.isRelative;
                nPerturbs              = 1;
            } else if (input_->sweeps.size() >= 2) {
                const auto&  d0         = input_->sweeps[0];
                const auto&  d1         = input_->sweeps[1];
                const size_t n1         = d1.values.size();
                perturbs[0].target      = d0.target;
                perturbs[0].val         = d0.values[(static_cast<size_t>(b) / n1) % d0.values.size()];
                perturbs[0].isRelative  = d0.isRelative;
                perturbs[1].target      = d1.target;
                perturbs[1].val         = d1.values[static_cast<size_t>(b) % n1];
                perturbs[1].isRelative  = d1.isRelative;
                nPerturbs               = 2;
            }
        }
        if (nPerturbs == 0) { continue; }

        bool dimHandledDevice[2] = {false, false};
        for (size_t dIdx = 0; dIdx < nPerturbs; ++dIdx) {
            const std::string& tgt = perturbs[dIdx].target;
            const double       val = perturbs[dIdx].val;
            if (tgt.empty()) {
                dimHandledDevice[dIdx] = true;
                continue;
            }
            if (tgt.front() == '@') {
                dimHandledDevice[dIdx]    = true;
                const size_t      pipePos = tgt.find('|');
                const bool        hasSub  = (pipePos != std::string::npos);
                const std::string baseCat = hasSub ? tgt.substr(0, pipePos) : tgt;
                const std::string subPat  = hasSub ? tgt.substr(pipePos + 1) : "";

                auto in_subckt = [&](const std::string& label) -> bool {
                    if (!hasSub) { return true; }
                    const size_t p = label.find('|');
                    return (p != std::string::npos) && glob_match(label.substr(p + 1), subPat);
                };

                if (baseCat == "@GLOBAL" || baseCat == "@ALL") {
                    for (size_t i = 0; i < ts.indScale.size(); ++i) {
                        if (in_subckt(inductors_[i].netlistInfo.label_)) { ts.indScale[i] *= val; }
                    }
                    for (size_t i = 0; i < ts.resScale.size(); ++i) {
                        if (in_subckt(resistors_[i].netlistInfo.label_)) { ts.resScale[i] *= val; }
                    }
                    for (size_t i = 0; i < ts.capScale.size(); ++i) {
                        if (in_subckt(capacitors_[i].netlistInfo.label_)) { ts.capScale[i] *= val; }
                    }
                    for (size_t i = 0; i < ts.jjScale.size(); ++i) {
                        if (in_subckt(jjs_[i].netlistInfo.label_)) { ts.jjScale[i] *= val; }
                    }
                    for (size_t i = 0; i < ts.nwScale.size(); ++i) {
                        if (in_subckt(nanowires_[i].netlistInfo.label_)) { ts.nwScale[i] *= val; }
                    }
                    for (size_t i = 0; i < ts.vsScale.size(); ++i) {
                        if (in_subckt(vsources_[i].netlistInfo.label_)) { ts.vsScale[i] *= val; }
                    }
                    for (size_t i = 0; i < ts.psScale.size(); ++i) {
                        if (in_subckt(psources_[i].netlistInfo.label_)) { ts.psScale[i] *= val; }
                    }
                    for (size_t i = 0; i < ts.csScale.size(); ++i) {
                        if (in_subckt(mObj.components.currentsources[i].netlistInfo.label_)) { ts.csScale[i] *= val; }
                    }
                } else if (baseCat == "@BIAS") {
                    for (size_t idx = 0; idx < ts.csScale.size(); ++idx) {
                        if (csIsBias[idx] && in_subckt(mObj.components.currentsources[idx].netlistInfo.label_)) {
                            ts.csScale[idx] *= val;
                        }
                    }
                    for (size_t idx = 0; idx < ts.vsScale.size(); ++idx) {
                        if (vsIsBias[idx] && in_subckt(vsources_[idx].netlistInfo.label_)) {
                            ts.vsScale[idx] *= val;
                        }
                    }
                } else if (baseCat == "@SRC") {
                    for (size_t i = 0; i < ts.vsScale.size(); ++i) {
                        if (in_subckt(vsources_[i].netlistInfo.label_)) { ts.vsScale[i] *= val; }
                    }
                    for (size_t i = 0; i < ts.psScale.size(); ++i) {
                        if (in_subckt(psources_[i].netlistInfo.label_)) { ts.psScale[i] *= val; }
                    }
                    for (size_t i = 0; i < ts.csScale.size(); ++i) {
                        if (in_subckt(mObj.components.currentsources[i].netlistInfo.label_)) { ts.csScale[i] *= val; }
                    }
                } else if (baseCat == "@ISRC" || baseCat == "@CS" || baseCat == "@I") {
                    for (size_t i = 0; i < ts.csScale.size(); ++i) {
                        if (in_subckt(mObj.components.currentsources[i].netlistInfo.label_)) { ts.csScale[i] *= val; }
                    }
                } else if (baseCat == "@VSRC" || baseCat == "@VS" || baseCat == "@V") {
                    for (size_t i = 0; i < ts.vsScale.size(); ++i) {
                        if (in_subckt(vsources_[i].netlistInfo.label_)) { ts.vsScale[i] *= val; }
                    }
                } else if (baseCat == "@PSRC" || baseCat == "@PS" || baseCat == "@P") {
                    for (size_t i = 0; i < ts.psScale.size(); ++i) {
                        if (in_subckt(psources_[i].netlistInfo.label_)) { ts.psScale[i] *= val; }
                    }
                } else if (baseCat == "@JJ" || baseCat == "@B") {
                    for (size_t i = 0; i < ts.jjScale.size(); ++i) {
                        if (in_subckt(jjs_[i].netlistInfo.label_)) { ts.jjScale[i] *= val; }
                    }
                } else if (baseCat == "@JJ_IC" || baseCat == "@B_IC" || baseCat == "@JJS_IC") {
                    for (size_t i = 0; i < ts.jjIcScale.size(); ++i) {
                        if (in_subckt(jjs_[i].netlistInfo.label_)) { ts.jjIcScale[i] *= val; }
                    }
                } else if (baseCat == "@IND" || baseCat == "@L") {
                    for (size_t i = 0; i < ts.indScale.size(); ++i) {
                        if (in_subckt(inductors_[i].netlistInfo.label_)) { ts.indScale[i] *= val; }
                    }
                } else if (baseCat == "@RES" || baseCat == "@R") {
                    for (size_t i = 0; i < ts.resScale.size(); ++i) {
                        if (in_subckt(resistors_[i].netlistInfo.label_)) { ts.resScale[i] *= val; }
                    }
                } else if (baseCat == "@CAP" || baseCat == "@C") {
                    for (size_t i = 0; i < ts.capScale.size(); ++i) {
                        if (in_subckt(capacitors_[i].netlistInfo.label_)) { ts.capScale[i] *= val; }
                    }
                } else if (baseCat == "@NW" || baseCat == "@N" || baseCat == "@NTRON" || baseCat == "@NANOWIRE") {
                    for (size_t i = 0; i < ts.nwScale.size(); ++i) {
                        if (in_subckt(nanowires_[i].netlistInfo.label_)) { ts.nwScale[i] *= val; }
                    }
                }
            } else if (tgt.rfind("IC:", 0) == 0) {
                const std::string jjPat = tgt.substr(3);
                const bool        hasWildcard
                        = (jjPat.find('*') != std::string::npos || jjPat.find('?') != std::string::npos
                           || jjPat.find(',') != std::string::npos);
                const bool useRel  = perturbs[dIdx].isRelative || hasWildcard;
                bool       matched = false;
                for (size_t idx = 0; idx < jjs_.size(); ++idx) {
                    if (match_label(jjs_[idx].netlistInfo.label_, jjPat)) {
                        ts.jjIcScale[idx] *= resolve_scale(val, jjs_[idx].model_.ic(), useRel);
                        matched = true;
                    }
                }
                dimHandledDevice[dIdx] = matched;
            } else if (tgt.rfind("PARAM:", 0) != 0) {
                const bool hasWildcard
                        = (tgt.find('*') != std::string::npos || tgt.find('?') != std::string::npos
                           || tgt.find(',') != std::string::npos);
                const bool useRel  = perturbs[dIdx].isRelative || hasWildcard;
                bool       matched = false;
                for (size_t idx = 0; idx < inductors_.size(); ++idx) {
                    if (match_label(inductors_[idx].netlistInfo.label_, tgt)) {
                        ts.indScale[idx] *= resolve_scale(val, inductors_[idx].netlistInfo.value_, useRel);
                        matched = true;
                    }
                }
                for (size_t idx = 0; idx < resistors_.size(); ++idx) {
                    if (match_label(resistors_[idx].netlistInfo.label_, tgt)) {
                        ts.resScale[idx] *= resolve_scale(val, resistors_[idx].netlistInfo.value_, useRel);
                        matched = true;
                    }
                }
                for (size_t idx = 0; idx < capacitors_.size(); ++idx) {
                    if (match_label(capacitors_[idx].netlistInfo.label_, tgt)) {
                        ts.capScale[idx] *= resolve_scale(val, capacitors_[idx].netlistInfo.value_, useRel);
                        matched = true;
                    }
                }
                for (size_t idx = 0; idx < jjs_.size(); ++idx) {
                    if (match_label(jjs_[idx].netlistInfo.label_, tgt)) {
                        ts.jjScale[idx] *= resolve_scale(val, jjs_[idx].area_, useRel);
                        matched = true;
                    }
                }
                for (size_t idx = 0; idx < nanowires_.size(); ++idx) {
                    if (match_label(nanowires_[idx].netlistInfo.label_, tgt)) {
                        ts.nwScale[idx] *= resolve_scale(val, nanowires_[idx].area_, useRel);
                        matched = true;
                    }
                }
                for (size_t idx = 0; idx < mObj.components.currentsources.size(); ++idx) {
                    if (match_label(mObj.components.currentsources[idx].netlistInfo.label_, tgt)) {
                        const double nomAmp = src_max_amp(mObj.components.currentsources[idx].sourceIndex_);
                        ts.csScale[idx] *= resolve_scale(val, nomAmp, useRel);
                        matched = true;
                    }
                }
                for (size_t idx = 0; idx < vsources_.size(); ++idx) {
                    if (match_label(vsources_[idx].netlistInfo.label_, tgt)) {
                        const double nomAmp = src_max_amp(vsources_[idx].sourceIndex_);
                        ts.vsScale[idx] *= resolve_scale(val, nomAmp, useRel);
                        matched = true;
                    }
                }
                for (size_t idx = 0; idx < psources_.size(); ++idx) {
                    if (match_label(psources_[idx].netlistInfo.label_, tgt)) {
                        const double nomAmp = src_max_amp(psources_[idx].sourceIndex_);
                        ts.psScale[idx] *= resolve_scale(val, nomAmp, useRel);
                        matched = true;
                    }
                }
                dimHandledDevice[dIdx] = matched;
            }
        }

        bool      anyParamMatched = false;
        param_map trialParams     = input_->parameters;
        for (size_t dIdx = 0; dIdx < nPerturbs; ++dIdx) {
            if (dimHandledDevice[dIdx]) { continue; }
            const auto&       dim     = perturbs[dIdx];
            const double      val     = dim.val;
            const std::string pTarget = (dim.target.rfind("PARAM:", 0) == 0) ? dim.target.substr(6) : dim.target;
            for (auto& kv : trialParams) {
                if (match_param_target(kv.first, pTarget)) {
                    const double nomVal = kv.second.get_value().value_or(1.0);
                    const double newVal = dim.isRelative ? (nomVal * val) : val;
                    kv.second.set_expression(Misc::precise_to_string(newVal));
                    anyParamMatched = true;
                }
            }
        }

        if (anyParamMatched && !input_->netlist.rawExpNetlist.empty()) {
            update_parameters(trialParams);
            std::unordered_set<std::string> changedParamNames;
            for (const auto& kv : trialParams) {
                auto itOrig = input_->parameters.find(kv.first);
                if (itOrig != input_->parameters.end()) {
                    const double vNew  = kv.second.get_value().value_or(0.0);
                    const double vOrig = itOrig->second.get_value().value_or(0.0);
                    if (std::abs(vNew - vOrig) > 1e-18 * std::max(1.0, std::abs(vOrig))) {
                        changedParamNames.insert(kv.first.name());
                    }
                }
            }

            size_t lOrd = 0, jOrd = 0, rOrd = 0, iOrd = 0, cOrd = 0, pOrd = 0, vOrd = 0;
            for (const auto& rawLine : input_->netlist.rawExpNetlist) {
                if (rawLine.first.empty() || rawLine.first.front().empty()) { continue; }
                const char devChar       = rawLine.first.front().at(0);
                bool       hasChangedRef = false;
                for (size_t tokIdx = 3; tokIdx < rawLine.first.size(); ++tokIdx) {
                    const std::string& tok = rawLine.first[tokIdx];
                    if (tok.find('{') != std::string::npos) {
                        hasChangedRef = true;
                        break;
                    }
                    for (const auto& cName : changedParamNames) {
                        if (tok.find(cName) != std::string::npos) {
                            hasChangedRef = true;
                            break;
                        }
                    }
                    if (hasChangedRef) { break; }
                }

                switch (devChar) {
                    case 'L':
                        if (hasChangedRef && lOrd < inductors_.size()) {
                            auto lineCopy = rawLine;
                            expand_inline_parameters(lineCopy, trialParams);
                            const double newVal = parse_param(lineCopy.first.at(3), trialParams, lineCopy.second);
                            const double nomVal = inductors_[lOrd].nominalValue_;
                            if (std::isfinite(newVal) && std::abs(nomVal) > 1e-30) {
                                ts.indScale[lOrd] *= (newVal / nomVal);
                            }
                        }
                        ++lOrd;
                        break;
                    case 'R':
                        if (hasChangedRef && rOrd < resistors_.size()) {
                            auto lineCopy = rawLine;
                            expand_inline_parameters(lineCopy, trialParams);
                            const double newVal = parse_param(lineCopy.first.at(3), trialParams, lineCopy.second);
                            const double nomVal = resistors_[rOrd].nominalValue_;
                            if (std::isfinite(newVal) && std::abs(nomVal) > 1e-30) {
                                ts.resScale[rOrd] *= (newVal / nomVal);
                            }
                        }
                        ++rOrd;
                        break;
                    case 'C':
                        if (hasChangedRef && cOrd < capacitors_.size()) {
                            auto lineCopy = rawLine;
                            expand_inline_parameters(lineCopy, trialParams);
                            const double newVal = parse_param(lineCopy.first.at(3), trialParams, lineCopy.second);
                            const double nomVal = capacitors_[cOrd].nominalValue_;
                            if (std::isfinite(newVal) && std::abs(nomVal) > 1e-30) {
                                ts.capScale[cOrd] *= (newVal / nomVal);
                            }
                        }
                        ++cOrd;
                        break;
                    case 'B':
                        if (hasChangedRef && jOrd < jjs_.size()) {
                            auto lineCopy = rawLine;
                            expand_inline_parameters(lineCopy, trialParams);
                            for (size_t tiIdx = 3; tiIdx < lineCopy.first.size(); ++tiIdx) {
                                const auto& ti = lineCopy.first[tiIdx];
                                if (ti.rfind("AREA=", 0) == 0) {
                                    const double newArea = parse_param(ti.substr(5), trialParams, lineCopy.second);
                                    const double nomArea = jjs_[jOrd].nominalArea_;
                                    if (std::isfinite(newArea) && std::abs(nomArea) > 1e-30) {
                                        ts.jjScale[jOrd] *= (newArea / nomArea);
                                    }
                                } else if (ti.rfind("IC=", 0) == 0 && jjs_[jOrd].nominalIc_.has_value()) {
                                    const double newIc = parse_param(ti.substr(3), trialParams, lineCopy.second);
                                    const double nomIc = jjs_[jOrd].nominalIc_.value();
                                    if (std::isfinite(newIc) && std::abs(nomIc) > 1e-30) {
                                        ts.jjScale[jOrd] *= (newIc / nomIc);
                                    }
                                }
                            }
                        }
                        ++jOrd;
                        break;
                    case 'I':
                        if (hasChangedRef && iOrd < mObj.components.currentsources.size()) {
                            auto lineCopy = rawLine;
                            expand_inline_parameters(lineCopy, trialParams);
                            std::swap(input_->parameters, trialParams);
                            Function fTrial;
                            fTrial.parse_function(Misc::vector_to_string(lineCopy.first), *input_, lineCopy.second);
                            std::swap(input_->parameters, trialParams);
                            const int32_t srcIdx
                                    = static_cast<int32_t>(mObj.components.currentsources[iOrd].sourceIndex_);
                            ts.srcOverrides.emplace_back(srcIdx, std::move(fTrial));
                        }
                        ++iOrd;
                        break;
                    case 'V':
                        if (hasChangedRef && vOrd < vsources_.size()) {
                            auto lineCopy = rawLine;
                            expand_inline_parameters(lineCopy, trialParams);
                            std::swap(input_->parameters, trialParams);
                            Function fTrial;
                            fTrial.parse_function(Misc::vector_to_string(lineCopy.first), *input_, lineCopy.second);
                            std::swap(input_->parameters, trialParams);
                            const int32_t srcIdx = static_cast<int32_t>(vsources_[vOrd].sourceIndex_);
                            ts.srcOverrides.emplace_back(srcIdx, std::move(fTrial));
                        }
                        ++vOrd;
                        break;
                    case 'P':
                        if (hasChangedRef && pOrd < psources_.size()) {
                            auto lineCopy = rawLine;
                            expand_inline_parameters(lineCopy, trialParams);
                            std::swap(input_->parameters, trialParams);
                            Function fTrial;
                            fTrial.parse_function(Misc::vector_to_string(lineCopy.first), *input_, lineCopy.second);
                            std::swap(input_->parameters, trialParams);
                            const int32_t srcIdx = static_cast<int32_t>(psources_[pOrd].sourceIndex_);
                            ts.srcOverrides.emplace_back(srcIdx, std::move(fTrial));
                        }
                        ++pOrd;
                        break;
                    default: break;
                }
            }
        }
    }
}

void Simulation::trans_sim_mc(Matrix& mObj) {
#ifndef SLU
    const int64_t B              = mcRuns_;
    const int64_t nParts         = static_cast<int64_t>(partitions_.size());
    const int64_t N              = static_cast<int64_t>(mObj.rp.size()) - 1;
    const int64_t totalStateRows = std::max<int64_t>(N, static_cast<int64_t>(x_.size()));

    std::vector<int32_t> globalToAbsLocal(totalStateRows, 0);
    int32_t              baseRowOffset = 0;
    for (int64_t p = 0; p < nParts; ++p) {
        const auto& part = partitions_[p];
        for (int64_t locR = 0; locR < part.n; ++locR) {
            globalToAbsLocal[part.globalRows[locR]] = baseRowOffset + static_cast<int32_t>(locR);
        }
        baseRowOffset += static_cast<int32_t>(part.n);
    }

    std::vector<GpuPartDesc> baseParts(nParts);
    std::vector<int32_t>     baseP;
    std::vector<int32_t>     baseQ;
    std::vector<int32_t>     baseLuRp;
    std::vector<int32_t>     baseLuDiag;
    std::vector<int32_t>     baseLuCi;
    std::vector<int32_t>     baseLuSrcNz;
    std::vector<double>      baseLuVal;
    std::vector<double>      basePartNz;
    std::vector<double>      baseXInit(baseRowOffset, 0.0);
    for (int64_t r = 0; r < totalStateRows; ++r) { baseXInit[globalToAbsLocal[r]] = x_[r]; }

    baseP.reserve(baseRowOffset);
    baseQ.reserve(baseRowOffset);
    baseLuDiag.reserve(baseRowOffset);
    baseLuRp.reserve(baseRowOffset + nParts);

    std::vector<GpuJJ>       baseJJs;
    std::vector<GpuRes>      baseRess;
    std::vector<GpuInd>      baseInds;
    std::vector<GpuMut>      baseMuts;
    std::vector<GpuCap>      baseCaps;
    std::vector<GpuVS>       baseVSs;
    std::vector<int32_t>     baseVSOrigIdx;
    std::vector<GpuPS>       basePSs;
    std::vector<int32_t>     basePSOrigIdx;
    std::vector<GpuCS>       baseCSs;
    std::vector<int32_t>     baseCSOrigIdx;
    std::vector<GpuCCVS>     baseCCVSs;
    std::vector<GpuVCCS>     baseVCCSs;
    std::vector<GpuTxHalf>   baseTxHalves;
    std::vector<GpuRelTrace> baseRelTraces;

    std::vector<int32_t> globalIndToGpuInd(inductors_.size(), -1);
    std::vector<int32_t> globalJJToGpuJJ(jjs_.size(), -1);
    std::vector<int32_t> globalResToGpuRes(resistors_.size(), -1);
    std::vector<int32_t> globalCapToGpuCap(capacitors_.size(), -1);
    {
        int32_t gIndCounter = 0;
        for (int64_t p = 0; p < nParts; ++p) {
            for (int64_t idx : partitions_[p].indIndices) { globalIndToGpuInd[idx] = gIndCounter++; }
        }
    }

    results.mcRowToSlot.assign(static_cast<size_t>(N), -1);

    int32_t curRowOff = 0;
    for (int64_t p = 0; p < nParts; ++p) {
        const auto& part = partitions_[p];
        if (!part.symbolic || !part.numeric || !part.symbolic->Q || !part.numeric->Pnum) {
            Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR);
            return;
        }
        const int32_t n    = static_cast<int32_t>(part.n);
        GpuPartDesc&  desc = baseParts[p];
        desc.n             = n;
        desc.rowStart      = curRowOff;
        desc.rpStart       = static_cast<int32_t>(baseLuRp.size());
        desc.luStart       = static_cast<int32_t>(baseLuCi.size());
        desc.nzStart       = static_cast<int32_t>(basePartNz.size());
        desc.nzCount       = static_cast<int32_t>(part.nz.size());

        basePartNz.insert(basePartNz.end(), part.nz.begin(), part.nz.end());

        std::vector<int32_t> invQ(n, 0);
        for (int32_t j = 0; j < n; ++j) {
            const int32_t pRow = static_cast<int32_t>(part.symbolic->Q[j]);
            const int32_t qCol = static_cast<int32_t>(part.numeric->Pnum[j]);
            baseP.push_back(pRow);
            baseQ.push_back(qCol);
            invQ[qCol] = j;
        }

        for (int32_t r = 0; r < n; ++r) {
            baseLuRp.push_back(static_cast<int32_t>(baseLuCi.size()) - desc.luStart);
            const int32_t origR  = baseP[curRowOff + r];
            const int64_t kStart = part.rp[origR];
            const int64_t kEnd   = part.rp[origR + 1];

            std::vector<std::pair<int32_t, int32_t>> origCols;
            origCols.reserve(static_cast<size_t>(kEnd - kStart + 4));
            for (int64_t k = kStart; k < kEnd; ++k) {
                origCols.emplace_back(invQ[part.ci[k]], desc.nzStart + static_cast<int32_t>(k));
            }
            std::sort(origCols.begin(), origCols.end());
            if (origCols.size() > 1) {
                size_t writePos = 0;
                for (size_t readPos = 1; readPos < origCols.size(); ++readPos) {
                    if (origCols[readPos].first == origCols[writePos].first) {
                        basePartNz[origCols[writePos].second] += basePartNz[origCols[readPos].second];
                    } else {
                        origCols[++writePos] = origCols[readPos];
                    }
                }
                origCols.resize(writePos + 1);
            }

            std::vector<std::pair<int32_t, int32_t>> rowEntries = origCols;
            {
                auto itDiag = std::lower_bound(rowEntries.begin(), rowEntries.end(), std::make_pair(r, -1));
                if (itDiag == rowEntries.end() || itDiag->first != r) {
                    rowEntries.insert(itDiag, std::make_pair(r, -1));
                }
            }
            for (size_t idx = 0; idx < rowEntries.size(); ++idx) {
                const int32_t colK = rowEntries[idx].first;
                if (colK >= r) { break; }
                const int32_t kDiag = baseLuDiag[curRowOff + colK];
                const int32_t kEndU = baseLuRp[desc.rpStart + colK + 1];
                for (int32_t idxU = kDiag + 1; idxU < kEndU; ++idxU) {
                    const int32_t colU = baseLuCi[desc.luStart + idxU];
                    auto          it
                            = std::lower_bound(rowEntries.begin(), rowEntries.end(), std::make_pair(colU, -1));
                    if (it == rowEntries.end() || it->first != colU) {
                        const size_t curIdx = idx;
                        rowEntries.insert(it, std::make_pair(colU, -1));
                        idx = curIdx;
                    }
                }
            }

            const int32_t rStart = static_cast<int32_t>(baseLuCi.size()) - desc.luStart;
            int32_t       rDiag  = -1;
            for (const auto& kv : rowEntries) {
                const int32_t localIdx = static_cast<int32_t>(baseLuCi.size()) - desc.luStart;
                if (kv.first == r) { rDiag = localIdx; }
                baseLuCi.push_back(kv.first);
                baseLuSrcNz.push_back(kv.second);
                baseLuVal.push_back((kv.second >= 0) ? basePartNz[kv.second] : 0.0);
            }
            if (rDiag < 0) { Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR); }
            baseLuDiag.push_back(rDiag);

            for (int32_t idxL = rStart; idxL < rDiag; ++idxL) {
                const int32_t colK  = baseLuCi[desc.luStart + idxL];
                const int32_t kDiag = baseLuDiag[curRowOff + colK];
                const int32_t kEndU = baseLuRp[desc.rpStart + colK + 1];
                const double  piv   = baseLuVal[desc.luStart + kDiag];
                if (piv == 0.0) { Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR); }
                const double mult               = baseLuVal[desc.luStart + idxL] / piv;
                baseLuVal[desc.luStart + idxL]  = mult;
                int32_t pI                      = idxL + 1;
                for (int32_t idxU = kDiag + 1; idxU < kEndU; ++idxU) {
                    const int32_t colU = baseLuCi[desc.luStart + idxU];
                    while (baseLuCi[desc.luStart + pI] < colU) { ++pI; }
                    baseLuVal[desc.luStart + pI] -= mult * baseLuVal[desc.luStart + idxU];
                }
            }
            if (baseLuVal[desc.luStart + rDiag] == 0.0) {
                Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR);
            }
        }
        baseLuRp.push_back(static_cast<int32_t>(baseLuCi.size()) - desc.luStart);
        desc.luNnz = static_cast<int32_t>(baseLuCi.size()) - desc.luStart;

        desc.jjStart = static_cast<int32_t>(baseJJs.size());
        desc.jjCount = static_cast<int32_t>(part.jjIndices.size());
        for (int64_t jIdx : part.jjIndices) {
            globalJJToGpuJJ[jIdx] = static_cast<int32_t>(baseJJs.size());
            const auto& jj        = jjs_[jIdx];
            const auto& m         = jj.model_;
            GpuJJ       gjj{};
            gjj.posIdx       = jj.indexInfo.posIndex_ ? globalToAbsLocal[jj.indexInfo.posIndex_.value()] : -1;
            gjj.negIdx       = jj.indexInfo.negIndex_ ? globalToAbsLocal[jj.indexInfo.negIndex_.value()] : -1;
            gjj.curIdx       = globalToAbsLocal[jj.indexInfo.currentIndex_.value()];
            gjj.varIdx       = globalToAbsLocal[jj.variableIndex_];
            gjj.nzIdx        = desc.nzStart + static_cast<int32_t>(jjPartNzIdx_[jIdx]);
            gjj.rtype        = m.rtype();
            gjj.tDep         = m.tDep() ? 1 : 0;
            const auto& cpr  = m.cpr();
            gjj.cprLen       = std::min<int32_t>(8, static_cast<int32_t>(cpr.size()));
            for (int32_t h = 0; h < gjj.cprLen; ++h) { gjj.cpr[h] = cpr[h]; }
            gjj.ic           = m.ic();
            gjj.c            = m.c();
            gjj.r0           = m.r0();
            gjj.rn           = m.rn();
            gjj.phiOff       = m.phiOff();
            gjj.t            = m.t();
            gjj.d            = m.d();
            gjj.del          = jj.del_;
            gjj.lowerB       = jj.lowerB_;
            gjj.upperB       = jj.upperB_;
            gjj.gLarge       = jj.gLarge_;
            gjj.negInvSubgap = jj.negInvSubgap_;
            gjj.negInvTrans  = jj.negInvTrans_;
            gjj.negInvNormal = jj.negInvNormal_;
            gjj.pn1          = jj.pn1_;
            gjj.pn2          = jj.pn2_;
            gjj.pn3          = jj.pn3_;
            gjj.pn4          = jj.pn4_;
            gjj.phi0         = jj.phi0_;
            gjj.vn1          = jj.vn1_;
            gjj.vn2          = jj.vn2_;
            gjj.vn3          = jj.vn3_;
            gjj.vn4          = jj.vn4_;
            gjj.vn5          = jj.vn5_;
            gjj.vn6          = jj.vn6_;
            gjj.it           = jj.it_;
            gjj.curNzVal     = jj.matrixInfo.nonZeros_.back();
            baseJJs.push_back(gjj);
        }

        desc.resStart = static_cast<int32_t>(baseRess.size());
        desc.resCount = static_cast<int32_t>(part.resIndices.size());
        for (int64_t rIdx : part.resIndices) {
            globalResToGpuRes[rIdx] = static_cast<int32_t>(baseRess.size());
            const auto& res         = resistors_[rIdx];
            GpuRes      gres{};
            gres.posIdx = res.indexInfo.posIndex_ ? globalToAbsLocal[res.indexInfo.posIndex_.value()] : -1;
            gres.negIdx = res.indexInfo.negIndex_ ? globalToAbsLocal[res.indexInfo.negIndex_.value()] : -1;
            gres.curIdx = globalToAbsLocal[res.indexInfo.currentIndex_.value()];
            gres.pn1    = res.pn1_;
            gres.pn2    = res.pn2_;
            baseRess.push_back(gres);
        }

        desc.indStart = static_cast<int32_t>(baseInds.size());
        desc.indCount = static_cast<int32_t>(part.indIndices.size());
        for (int64_t lIdx : part.indIndices) {
            const auto& ind = inductors_[lIdx];
            GpuInd      gind{};
            gind.curIdx   = globalToAbsLocal[ind.indexInfo.currentIndex_.value()];
            gind.L        = ind.netlistInfo.value_;
            gind.In2      = ind.In2_;
            gind.In3      = ind.In3_;
            gind.In4      = ind.In4_;
            gind.mutStart = static_cast<int32_t>(baseMuts.size());
            gind.mutCount = static_cast<int32_t>(ind.get_mutualInductance().size());
            for (const auto& m : ind.get_mutualInductance()) {
                GpuMut gmut{};
                gmut.targetIndIdx = globalIndToGpuInd[m.first];
                gmut.targetCurIdx = globalToAbsLocal[inductors_[m.first].indexInfo.currentIndex_.value()];
                gmut.M            = m.second;
                baseMuts.push_back(gmut);
            }
            baseInds.push_back(gind);
        }

        desc.capStart = static_cast<int32_t>(baseCaps.size());
        desc.capCount = static_cast<int32_t>(part.capIndices.size());
        for (int64_t cIdx : part.capIndices) {
            globalCapToGpuCap[cIdx] = static_cast<int32_t>(baseCaps.size());
            const auto& cap         = capacitors_[cIdx];
            GpuCap      gcap{};
            gcap.posIdx = cap.indexInfo.posIndex_ ? globalToAbsLocal[cap.indexInfo.posIndex_.value()] : -1;
            gcap.negIdx = cap.indexInfo.negIndex_ ? globalToAbsLocal[cap.indexInfo.negIndex_.value()] : -1;
            gcap.curIdx = globalToAbsLocal[cap.indexInfo.currentIndex_.value()];
            gcap.pn1    = cap.pn1_;
            gcap.pn2    = cap.pn2_;
            gcap.pn3    = cap.pn3_;
            gcap.pn4    = cap.pn4_;
            baseCaps.push_back(gcap);
        }

        desc.vsStart = static_cast<int32_t>(baseVSs.size());
        desc.vsCount = static_cast<int32_t>(part.vsIndices.size());
        for (int64_t vIdx : part.vsIndices) {
            const auto& vs = vsources_[vIdx];
            GpuVS       gvs{};
            gvs.posIdx = vs.indexInfo.posIndex_ ? globalToAbsLocal[vs.indexInfo.posIndex_.value()] : -1;
            gvs.negIdx = vs.indexInfo.negIndex_ ? globalToAbsLocal[vs.indexInfo.negIndex_.value()] : -1;
            gvs.curIdx = globalToAbsLocal[vs.indexInfo.currentIndex_.value()];
            gvs.srcIdx = static_cast<int32_t>(vs.sourceIndex_);
            gvs.pn1    = vs.pn1_;
            gvs.pn2    = vs.pn2_;
            baseVSs.push_back(gvs);
            baseVSOrigIdx.push_back(static_cast<int32_t>(vIdx));
        }

        desc.psStart = static_cast<int32_t>(basePSs.size());
        desc.psCount = static_cast<int32_t>(part.psIndices.size());
        for (int64_t pIdx : part.psIndices) {
            const auto& ps = psources_[pIdx];
            GpuPS       gps{};
            gps.curIdx = globalToAbsLocal[ps.indexInfo.currentIndex_.value()];
            gps.srcIdx = static_cast<int32_t>(ps.sourceIndex_);
            basePSs.push_back(gps);
            basePSOrigIdx.push_back(static_cast<int32_t>(pIdx));
        }

        desc.csStart = static_cast<int32_t>(baseCSs.size());
        desc.csCount = static_cast<int32_t>(part.csIndices.size());
        for (int64_t cIdx : part.csIndices) {
            const auto& cs = mObj.components.currentsources[cIdx];
            GpuCS       gcs{};
            gcs.posIdx = cs.indexInfo.posIndex_ ? globalToAbsLocal[cs.indexInfo.posIndex_.value()] : -1;
            gcs.negIdx = cs.indexInfo.negIndex_ ? globalToAbsLocal[cs.indexInfo.negIndex_.value()] : -1;
            gcs.srcIdx = static_cast<int32_t>(cs.sourceIndex_);
            baseCSs.push_back(gcs);
            baseCSOrigIdx.push_back(static_cast<int32_t>(cIdx));
        }

        desc.ccvsStart = static_cast<int32_t>(baseCCVSs.size());
        desc.ccvsCount = static_cast<int32_t>(part.ccvsIndices.size());
        for (int64_t idx : part.ccvsIndices) {
            const auto& ccvs = ccvss_[idx];
            GpuCCVS     gccvs{};
            gccvs.posIdx = ccvs.indexInfo.posIndex_ ? globalToAbsLocal[ccvs.indexInfo.posIndex_.value()] : -1;
            gccvs.negIdx = ccvs.indexInfo.negIndex_ ? globalToAbsLocal[ccvs.indexInfo.negIndex_.value()] : -1;
            gccvs.curIdx = globalToAbsLocal[ccvs.indexInfo.currentIndex_.value()];
            baseCCVSs.push_back(gccvs);
        }

        desc.vccsStart = static_cast<int32_t>(baseVCCSs.size());
        desc.vccsCount = static_cast<int32_t>(part.vccsIndices.size());
        for (int64_t idx : part.vccsIndices) {
            const auto& vccs = vccss_[idx];
            GpuVCCS     gvccs{};
            gvccs.posIdx2 = vccs.posIndex2_ ? globalToAbsLocal[vccs.posIndex2_.value()] : -1;
            gvccs.negIdx2 = vccs.negIndex2_ ? globalToAbsLocal[vccs.negIndex2_.value()] : -1;
            gvccs.curIdx  = globalToAbsLocal[vccs.indexInfo.currentIndex_.value()];
            baseVCCSs.push_back(gvccs);
        }

        desc.txHalfStart = static_cast<int32_t>(baseTxHalves.size());
        for (int64_t tIdx : part.txPort1Indices) {
            const auto& tx = txlines_[tIdx];
            GpuTxHalf   gtxh{};
            gtxh.txIdx   = static_cast<int32_t>(tIdx);
            gtxh.isPort2 = 0;
            gtxh.posIdx  = tx.indexInfo.posIndex_ ? globalToAbsLocal[tx.indexInfo.posIndex_.value()] : -1;
            gtxh.negIdx  = tx.indexInfo.negIndex_ ? globalToAbsLocal[tx.indexInfo.negIndex_.value()] : -1;
            gtxh.curIdx  = globalToAbsLocal[tx.indexInfo.currentIndex_.value()];
            gtxh.n1      = tx.n1_1_;
            gtxh.n2      = tx.n2_1_;
            baseTxHalves.push_back(gtxh);
        }
        for (int64_t tIdx : part.txPort2Indices) {
            const auto& tx = txlines_[tIdx];
            GpuTxHalf   gtxh{};
            gtxh.txIdx   = static_cast<int32_t>(tIdx);
            gtxh.isPort2 = 1;
            gtxh.posIdx  = tx.posIndex2_ ? globalToAbsLocal[tx.posIndex2_.value()] : -1;
            gtxh.negIdx  = tx.negIndex2_ ? globalToAbsLocal[tx.negIndex2_.value()] : -1;
            gtxh.curIdx  = globalToAbsLocal[tx.currentIndex2_];
            gtxh.n1      = tx.n1_2_;
            gtxh.n2      = tx.n2_2_;
            baseTxHalves.push_back(gtxh);
        }
        desc.txHalfCount = static_cast<int32_t>(baseTxHalves.size()) - desc.txHalfStart;

        desc.relStart = static_cast<int32_t>(baseRelTraces.size());
        desc.relCount = static_cast<int32_t>(part.traceGlobalRows.size());
        for (int64_t globR : part.traceGlobalRows) {
            const int32_t slot          = static_cast<int32_t>(baseRelTraces.size());
            results.mcRowToSlot[globR]  = slot;
            GpuRelTrace grt{};
            grt.localAbsIdx = globalToAbsLocal[globR];
            grt.traceSlot   = slot;
            baseRelTraces.push_back(grt);
        }

        curRowOff += n;
    }

    std::vector<GpuTxLine>      baseTxLines(txlines_.size());
    std::vector<GpuTxHistEntry> baseTxHist;
    int32_t                     baseHistOff = 0;
    for (size_t idx = 0; idx < txlines_.size(); ++idx) {
        const auto& tx      = txlines_[idx];
        GpuTxLine&  gtx     = baseTxLines[idx];
        gtx.z0              = tx.netlistInfo.value_;
        gtx.atten           = tx.atten_;
        gtx.k               = tx.timestepDelay_;
        gtx.fracDelay       = tx.fracDelay_;
        gtx.loadedSteps     = tx.loadedSteps_;
        gtx.histOffset      = baseHistOff;
        gtx.histSize        = static_cast<int32_t>(tx.histSize_);
        baseHistOff        += gtx.histSize;
        for (const auto& h : tx.hist_) { baseTxHist.push_back({h.v1, h.v2, h.i1, h.i2}); }
    }

    // Replicate and perturb across all B Monte Carlo trials in parallel
    const int64_t nPartsTotal   = B * nParts;
    const int32_t nBaseRows     = baseRowOffset;
    const int64_t nBaseRp       = static_cast<int64_t>(baseLuRp.size());
    const int64_t nBaseLu       = static_cast<int64_t>(baseLuCi.size());
    const int64_t nBasePartNz   = static_cast<int64_t>(basePartNz.size());
    const int64_t nBaseJJs      = static_cast<int64_t>(baseJJs.size());
    const int64_t nBaseRess     = static_cast<int64_t>(baseRess.size());
    const int64_t nBaseInds     = static_cast<int64_t>(baseInds.size());
    const int64_t nBaseMuts     = static_cast<int64_t>(baseMuts.size());
    const int64_t nBaseCaps     = static_cast<int64_t>(baseCaps.size());
    const int64_t nBaseVSs      = static_cast<int64_t>(baseVSs.size());
    const int64_t nBasePSs      = static_cast<int64_t>(basePSs.size());
    const int64_t nBaseCSs      = static_cast<int64_t>(baseCSs.size());
    const int64_t nBaseCCVSs    = static_cast<int64_t>(baseCCVSs.size());
    const int64_t nBaseVCCSs    = static_cast<int64_t>(baseVCCSs.size());
    const int64_t nBaseTxHalves = static_cast<int64_t>(baseTxHalves.size());
    const int64_t nBaseTraces   = static_cast<int64_t>(baseRelTraces.size());
    const int64_t nBaseTxLines  = static_cast<int64_t>(baseTxLines.size());
    const int64_t nBaseTxHist   = static_cast<int64_t>(baseTxHist.size());

    std::vector<GpuPartDesc>    allParts(nPartsTotal);
    std::vector<int32_t>        allP(B * nBaseRows);
    std::vector<int32_t>        allQ(B * nBaseRows);
    std::vector<int32_t>        allLuRp(B * nBaseRp);
    std::vector<int32_t>        allLuDiag(B * nBaseRows);
    std::vector<int32_t>        allLuCi(B * nBaseLu);
    std::vector<int32_t>        allLuSrcNz(B * nBaseLu);
    std::vector<double>         allLuVal(B * nBaseLu);
    std::vector<double>         allPartNz(B * nBasePartNz);
    std::vector<double>         allXInit(B * nBaseRows);
    std::vector<GpuJJ>          allJJs(B * nBaseJJs);
    std::vector<GpuRes>         allRess(B * nBaseRess);
    std::vector<GpuInd>         allInds(B * nBaseInds);
    std::vector<GpuMut>         allMuts(B * nBaseMuts);
    std::vector<GpuCap>         allCaps(B * nBaseCaps);
    std::vector<GpuVS>          allVSs(B * nBaseVSs);
    std::vector<GpuPS>          allPSs(B * nBasePSs);
    std::vector<GpuCS>          allCSs(B * nBaseCSs);
    std::vector<GpuCCVS>        allCCVSs(B * nBaseCCVSs);
    std::vector<GpuVCCS>        allVCCSs(B * nBaseVCCSs);
    std::vector<GpuTxHalf>      allTxHalves(B * nBaseTxHalves);
    std::vector<GpuRelTrace>    allRelTraces(B * nBaseTraces);
    std::vector<GpuTxLine>      allTxLines(B * nBaseTxLines);
    std::vector<GpuTxHistEntry> allTxHist(B * nBaseTxHist);

    std::vector<TrialDeviceScales> trialScales;
    compute_trial_scales(mObj, trialScales);
    const bool isSweep = (input_ != nullptr
                          && ((input_->argSweep && !input_->sweeps.empty())
                              || ((input_->argMargins || input_->argSens) && !input_->marginTargets.empty())));

    bool setupSingErr = false;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (parallel_ || gpu_) reduction(|| : setupSingErr)
#endif
    for (int64_t b = 0; b < B; ++b) {
        const auto&         ts         = trialScales[b];
        const int32_t       rowOffB    = static_cast<int32_t>(b * nBaseRows);
        const int32_t rpOffB     = static_cast<int32_t>(b * nBaseRp);
        const int32_t luOffB     = static_cast<int32_t>(b * nBaseLu);
        const int32_t nzOffB     = static_cast<int32_t>(b * nBasePartNz);
        const int32_t jjOffB     = static_cast<int32_t>(b * nBaseJJs);
        const int32_t resOffB    = static_cast<int32_t>(b * nBaseRess);
        const int32_t indOffB    = static_cast<int32_t>(b * nBaseInds);
        const int32_t mutOffB    = static_cast<int32_t>(b * nBaseMuts);
        const int32_t capOffB    = static_cast<int32_t>(b * nBaseCaps);
        const int32_t vsOffB     = static_cast<int32_t>(b * nBaseVSs);
        const int32_t psOffB     = static_cast<int32_t>(b * nBasePSs);
        const int32_t csOffB     = static_cast<int32_t>(b * nBaseCSs);
        const int32_t ccvsOffB   = static_cast<int32_t>(b * nBaseCCVSs);
        const int32_t vccsOffB   = static_cast<int32_t>(b * nBaseVCCSs);
        const int32_t txHalfOffB = static_cast<int32_t>(b * nBaseTxHalves);
        const int32_t relOffB    = static_cast<int32_t>(b * nBaseTraces);
        const int32_t txLineOffB = static_cast<int32_t>(b * nBaseTxLines);
        const int32_t txHistOffB = static_cast<int32_t>(b * nBaseTxHist);

        std::copy(baseP.begin(), baseP.end(), allP.begin() + rowOffB);
        std::copy(baseQ.begin(), baseQ.end(), allQ.begin() + rowOffB);
        std::copy(baseLuRp.begin(), baseLuRp.end(), allLuRp.begin() + rpOffB);
        std::copy(baseLuDiag.begin(), baseLuDiag.end(), allLuDiag.begin() + rowOffB);
        std::copy(baseLuCi.begin(), baseLuCi.end(), allLuCi.begin() + luOffB);
        for (int64_t idx = 0; idx < nBaseLu; ++idx) {
            const int32_t src         = baseLuSrcNz[idx];
            allLuSrcNz[luOffB + idx]  = (src >= 0) ? (src + nzOffB) : -1;
        }
        std::copy(baseLuVal.begin(), baseLuVal.end(), allLuVal.begin() + luOffB);
        std::copy(basePartNz.begin(), basePartNz.end(), allPartNz.begin() + nzOffB);
        std::copy(baseXInit.begin(), baseXInit.end(), allXInit.begin() + rowOffB);

        for (int64_t p = 0; p < nParts; ++p) {
            GpuPartDesc desc  = baseParts[p];
            desc.rowStart    += rowOffB;
            desc.rpStart     += rpOffB;
            desc.luStart     += luOffB;
            desc.nzStart     += nzOffB;
            desc.jjStart     += jjOffB;
            desc.resStart    += resOffB;
            desc.indStart    += indOffB;
            desc.capStart    += capOffB;
            desc.vsStart     += vsOffB;
            desc.psStart     += psOffB;
            desc.csStart     += csOffB;
            desc.ccvsStart   += ccvsOffB;
            desc.vccsStart   += vccsOffB;
            desc.txHalfStart += txHalfOffB;
            desc.relStart    += relOffB;
            allParts[b * nParts + p] = desc;
        }

        for (int64_t idx = 0; idx < nBaseJJs; ++idx) {
            GpuJJ gjj   = baseJJs[idx];
            if (gjj.posIdx >= 0) { gjj.posIdx += rowOffB; }
            if (gjj.negIdx >= 0) { gjj.negIdx += rowOffB; }
            gjj.curIdx += rowOffB;
            gjj.varIdx += rowOffB;
            gjj.nzIdx  += nzOffB;
            allJJs[jjOffB + idx] = gjj;
        }
        for (int64_t idx = 0; idx < nBaseRess; ++idx) {
            GpuRes gres = baseRess[idx];
            if (gres.posIdx >= 0) { gres.posIdx += rowOffB; }
            if (gres.negIdx >= 0) { gres.negIdx += rowOffB; }
            gres.curIdx += rowOffB;
            allRess[resOffB + idx] = gres;
        }
        for (int64_t idx = 0; idx < nBaseInds; ++idx) {
            GpuInd gind    = baseInds[idx];
            gind.curIdx   += rowOffB;
            gind.mutStart += mutOffB;
            allInds[indOffB + idx] = gind;
        }
        for (int64_t idx = 0; idx < nBaseMuts; ++idx) {
            GpuMut gmut        = baseMuts[idx];
            gmut.targetIndIdx += indOffB;
            gmut.targetCurIdx += rowOffB;
            allMuts[mutOffB + idx] = gmut;
        }
        for (int64_t idx = 0; idx < nBaseCaps; ++idx) {
            GpuCap gcap = baseCaps[idx];
            if (gcap.posIdx >= 0) { gcap.posIdx += rowOffB; }
            if (gcap.negIdx >= 0) { gcap.negIdx += rowOffB; }
            gcap.curIdx += rowOffB;
            allCaps[capOffB + idx] = gcap;
        }
        for (int64_t idx = 0; idx < nBaseVSs; ++idx) {
            GpuVS gvs = baseVSs[idx];
            if (gvs.posIdx >= 0) { gvs.posIdx += rowOffB; }
            if (gvs.negIdx >= 0) { gvs.negIdx += rowOffB; }
            gvs.curIdx += rowOffB;
            gvs.scale   = ts.vsScale[baseVSOrigIdx[idx]];
            allVSs[vsOffB + idx] = gvs;
        }
        for (int64_t idx = 0; idx < nBasePSs; ++idx) {
            GpuPS gps   = basePSs[idx];
            gps.curIdx += rowOffB;
            gps.scale   = ts.psScale[basePSOrigIdx[idx]];
            allPSs[psOffB + idx] = gps;
        }
        for (int64_t idx = 0; idx < nBaseCSs; ++idx) {
            GpuCS gcs = baseCSs[idx];
            if (gcs.posIdx >= 0) { gcs.posIdx += rowOffB; }
            if (gcs.negIdx >= 0) { gcs.negIdx += rowOffB; }
            gcs.scale = ts.csScale[baseCSOrigIdx[idx]];
            allCSs[csOffB + idx] = gcs;
        }
        for (int64_t idx = 0; idx < nBaseCCVSs; ++idx) {
            GpuCCVS gccvs = baseCCVSs[idx];
            if (gccvs.posIdx >= 0) { gccvs.posIdx += rowOffB; }
            if (gccvs.negIdx >= 0) { gccvs.negIdx += rowOffB; }
            gccvs.curIdx += rowOffB;
            allCCVSs[ccvsOffB + idx] = gccvs;
        }
        for (int64_t idx = 0; idx < nBaseVCCSs; ++idx) {
            GpuVCCS gvccs = baseVCCSs[idx];
            if (gvccs.posIdx2 >= 0) { gvccs.posIdx2 += rowOffB; }
            if (gvccs.negIdx2 >= 0) { gvccs.negIdx2 += rowOffB; }
            gvccs.curIdx += rowOffB;
            allVCCSs[vccsOffB + idx] = gvccs;
        }
        for (int64_t idx = 0; idx < nBaseTxHalves; ++idx) {
            GpuTxHalf gtxh = baseTxHalves[idx];
            gtxh.txIdx    += txLineOffB;
            if (gtxh.posIdx >= 0) { gtxh.posIdx += rowOffB; }
            if (gtxh.negIdx >= 0) { gtxh.negIdx += rowOffB; }
            gtxh.curIdx += rowOffB;
            allTxHalves[txHalfOffB + idx] = gtxh;
        }
        for (int64_t idx = 0; idx < nBaseTraces; ++idx) {
            GpuRelTrace grt  = baseRelTraces[idx];
            grt.localAbsIdx += rowOffB;
            grt.traceSlot   += relOffB;
            allRelTraces[relOffB + idx] = grt;
        }
        for (int64_t idx = 0; idx < nBaseTxLines; ++idx) {
            GpuTxLine gtx   = baseTxLines[idx];
            gtx.histOffset += txHistOffB;
            allTxLines[txLineOffB + idx] = gtx;
        }
        std::copy(baseTxHist.begin(), baseTxHist.end(), allTxHist.begin() + txHistOffB);

        if (isSweep || b > 0) {
            std::vector<double> newIndL(inductors_.size(), 0.0);
            for (size_t lIdx = 0; lIdx < inductors_.size(); ++lIdx) {
                const auto&   ind   = inductors_[lIdx];
                const double  baseL = ind.netlistInfo.value_;
                const double  L     = baseL * ts.indScale[lIdx];
                newIndL[lIdx]       = L;
                const int32_t gInd  = globalIndToGpuInd[lIdx];
                if (gInd >= 0) { allInds[indOffB + gInd].L = L; }
                const int64_t p     = indPartIdx_[lIdx];
                const int64_t nzLoc = indPartNzIdx_[lIdx];
                if (nzLoc >= 0) {
                    const double baseDiag = (atyp_ == AnalysisType::Voltage) ? (-(3.0 / (2.0 * stepSize_)) * baseL)
                                                                             : (-(baseL / Constants::SIGMA));
                    const double newDiag  = (atyp_ == AnalysisType::Voltage) ? (-(3.0 / (2.0 * stepSize_)) * L)
                                                                             : (-(L / Constants::SIGMA));
                    allPartNz[nzOffB + baseParts[p].nzStart + nzLoc] += (newDiag - baseDiag);
                }
            }

            for (size_t lIdx = 0; lIdx < inductors_.size(); ++lIdx) {
                const auto&   ind   = inductors_[lIdx];
                const auto&   muts  = ind.get_mutualInductance();
                const int32_t gInd  = globalIndToGpuInd[lIdx];
                const int64_t p     = indPartIdx_[lIdx];
                const double  baseL = ind.netlistInfo.value_;
                const double  L1    = newIndL[lIdx];
                for (size_t mIdx = 0; mIdx < muts.size(); ++mIdx) {
                    const int64_t tIdx   = muts[mIdx].first;
                    const double  baseM  = muts[mIdx].second;
                    const double  baseL2 = inductors_[tIdx].netlistInfo.value_;
                    const double  L2     = newIndL[tIdx];
                    const double  denom  = baseL * baseL2;
                    const double  M      = (denom > 0.0) ? (baseM * std::sqrt((L1 * L2) / denom)) : baseM;
                    if (gInd >= 0) {
                        const int32_t mSlot = allInds[indOffB + gInd].mutStart + static_cast<int32_t>(mIdx);
                        allMuts[mSlot].M    = M;
                    }
                    const int64_t nzLoc = indMutPartNzIdx_[lIdx][mIdx];
                    if (nzLoc >= 0) {
                        const double baseOff = (atyp_ == AnalysisType::Voltage) ? (-(3.0 / (2.0 * stepSize_)) * baseM)
                                                                                : (-(baseM / Constants::SIGMA));
                        const double newOff  = (atyp_ == AnalysisType::Voltage) ? (-(3.0 / (2.0 * stepSize_)) * M)
                                                                                : (-(M / Constants::SIGMA));
                        allPartNz[nzOffB + baseParts[p].nzStart + nzLoc] += (newOff - baseOff);
                    }
                }
            }

            for (size_t rIdx = 0; rIdx < resistors_.size(); ++rIdx) {
                const auto&   res   = resistors_[rIdx];
                const double  baseR = res.netlistInfo.value_;
                const double  R     = baseR * ts.resScale[rIdx];
                const int64_t p     = resPartIdx_[rIdx];
                const int64_t nzLoc = resPartNzIdx_[rIdx];
                if (nzLoc >= 0 && std::abs(R) > 1e-30) {
                    const double baseDiag = (atyp_ == AnalysisType::Voltage)
                                                    ? (-baseR)
                                                    : (-((2.0 * stepSize_) / 3.0) * (baseR / Constants::SIGMA));
                    const double newDiag  = (atyp_ == AnalysisType::Voltage)
                                                    ? (-R)
                                                    : (-((2.0 * stepSize_) / 3.0) * (R / Constants::SIGMA));
                    allPartNz[nzOffB + baseParts[p].nzStart + nzLoc] += (newDiag - baseDiag);
                }
            }

            for (size_t cIdx = 0; cIdx < capacitors_.size(); ++cIdx) {
                const auto&   cap   = capacitors_[cIdx];
                const double  baseC = cap.netlistInfo.value_;
                const double  C     = baseC * ts.capScale[cIdx];
                const int64_t p     = capPartIdx_[cIdx];
                const int64_t nzLoc = capPartNzIdx_[cIdx];
                if (nzLoc >= 0 && std::abs(C) > 1e-30) {
                    const double baseDiag = (atyp_ == AnalysisType::Voltage)
                                                    ? (-((2.0 * stepSize_) / (3.0 * baseC)))
                                                    : (-((4.0 * stepSize_ * stepSize_)
                                                         / (9.0 * Constants::SIGMA * baseC)));
                    const double newDiag  = (atyp_ == AnalysisType::Voltage)
                                                    ? (-((2.0 * stepSize_) / (3.0 * C)))
                                                    : (-((4.0 * stepSize_ * stepSize_)
                                                         / (9.0 * Constants::SIGMA * C)));
                    allPartNz[nzOffB + baseParts[p].nzStart + nzLoc] += (newDiag - baseDiag);
                }
            }

            for (size_t jIdx = 0; jIdx < jjs_.size(); ++jIdx) {
                const auto&   jj      = jjs_[jIdx];
                const double  area    = jj.area_ * ts.jjScale[jIdx];
                const double  icScale = ts.jjIcScale[jIdx];
                const int32_t gJJ     = globalJJToGpuJJ[jIdx];
                const int64_t p       = jjPartIdx_[jIdx];
                const int64_t nzLoc   = jjPartNzIdx_[jIdx];
                if (gJJ >= 0 && std::abs(area) > 1e-30) {
                    GpuJJ&       gjj     = allJJs[jjOffB + gJJ];
                    const double baseNz  = gjj.curNzVal;
                    gjj.ic               = jj.baseModel_.ic() * area * icScale;
                    gjj.rn               = jj.baseModel_.rn() / area;
                    gjj.r0               = (jj.baseModel_.rtype() == 0) ? gjj.rn : (jj.baseModel_.r0() / area);
                    gjj.c                = jj.baseModel_.c() * area;
                    gjj.gLarge           = gjj.ic / (jj.baseModel_.icFct() * jj.baseModel_.deltaV());
                    gjj.negInvSubgap     = -(1.0 / (((3.0 * gjj.c) / (2.0 * stepSize_)) + (1.0 / gjj.r0)));
                    gjj.negInvNormal     = -(1.0 / (((3.0 * gjj.c) / (2.0 * stepSize_)) + (1.0 / gjj.rn)));
                    gjj.negInvTrans      = -(1.0 / (((3.0 * gjj.c) / (2.0 * stepSize_)) + gjj.gLarge));
                    gjj.curNzVal         = (gjj.rtype == 1) ? gjj.negInvSubgap : gjj.negInvNormal;
                    if (nzLoc >= 0) {
                        allPartNz[nzOffB + baseParts[p].nzStart + nzLoc] += (gjj.curNzVal - baseNz);
                    }
                }
            }

            // Refactorize all partitions of Trial b using sparse IKJ elimination
            for (int64_t p = 0; p < nParts; ++p) {
                const GpuPartDesc& desc = allParts[b * nParts + p];
                for (int32_t idx = 0; idx < desc.luNnz; ++idx) {
                    const int32_t src             = allLuSrcNz[desc.luStart + idx];
                    allLuVal[desc.luStart + idx]  = (src >= 0) ? allPartNz[src] : 0.0;
                }
                for (int32_t r = 0; r < desc.n; ++r) {
                    const int32_t rStart = allLuRp[desc.rpStart + r];
                    const int32_t rDiag  = allLuDiag[desc.rowStart + r];
                    for (int32_t idxL = rStart; idxL < rDiag; ++idxL) {
                        const int32_t colK  = allLuCi[desc.luStart + idxL];
                        const int32_t kDiag = allLuDiag[desc.rowStart + colK];
                        const int32_t kEndU = allLuRp[desc.rpStart + colK + 1];
                        const double  piv   = allLuVal[desc.luStart + kDiag];
                        if (piv == 0.0) {
                            setupSingErr = true;
                            break;
                        }
                        const double mult              = allLuVal[desc.luStart + idxL] / piv;
                        allLuVal[desc.luStart + idxL]  = mult;
                        int32_t pI                     = idxL + 1;
                        for (int32_t idxU = kDiag + 1; idxU < kEndU; ++idxU) {
                            const int32_t colU = allLuCi[desc.luStart + idxU];
                            while (allLuCi[desc.luStart + pI] < colU) { ++pI; }
                            allLuVal[desc.luStart + pI] -= mult * allLuVal[desc.luStart + idxU];
                        }
                    }
                    if (setupSingErr || allLuVal[desc.luStart + rDiag] == 0.0) {
                        setupSingErr = true;
                        break;
                    }
                }
            }
        }
    }
    if (setupSingErr) { Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR); }

    results.timeAxis.clear();
    results.timeAxis.reserve(static_cast<size_t>(numKeptSteps_));
    for (int64_t i = 0; i < simSize_; ++i) {
        if (keptSlot_[i] >= 0) { results.timeAxis.push_back(i * stepSize_); }
    }

    bool hasSrcOverrides = false;
    for (int64_t b = 0; b < B; ++b) {
        if (!trialScales[b].srcOverrides.empty()) {
            hasSrcOverrides = true;
            break;
        }
    }
    (void) hasSrcOverrides;

#ifdef JOSIM_CUDA
    if (gpu_ && !hasSrcOverrides) {
        cudaSolver_   = std::make_unique<CudaPartitionSolver>();
        const bool ok = cudaSolver_->initialize(static_cast<int32_t>(nPartsTotal),
                                                static_cast<int32_t>(B * nBaseRows),
                                                static_cast<int32_t>(mObj.sourcegen.size()),
                                                static_cast<int32_t>(windowSize_),
                                                static_cast<int32_t>(allRelTraces.size()),
                                                static_cast<int32_t>(numKeptSteps_),
                                                simSize_,
                                                stepSize_,
                                                (atyp_ == AnalysisType::Voltage) ? 0 : 1,
                                                allParts,
                                                allP,
                                                allQ,
                                                allLuRp,
                                                allLuDiag,
                                                allLuCi,
                                                allLuSrcNz,
                                                allLuVal,
                                                allPartNz,
                                                allXInit,
                                                allJJs,
                                                allRess,
                                                allInds,
                                                allMuts,
                                                allCaps,
                                                allVSs,
                                                allPSs,
                                                allCSs,
                                                allCCVSs,
                                                allVCCSs,
                                                allTxHalves,
                                                allTxLines,
                                                allTxHist,
                                                allRelTraces,
                                                keptSlot_,
                                                static_cast<int32_t>(B));
        if (ok) {
            if (verb_ >= 1) {
                std::cout << "JoSIM: Initialized CUDA GPU Batched Monte Carlo Solver (" << B << " trials x " << nParts
                          << " partitions = " << nPartsTotal << " blocks, window W = " << windowSize_ << ")\n";
            }
            ProgressBar bar;
            if (!minOut_) {
                bar.create_thread();
                bar.set_bar_width(30);
                bar.fill_bar_progress_with("O");
                bar.fill_bar_remainder_with(" ");
                bar.set_status_text("Simulating MC (GPU)");
                bar.set_total(static_cast<float>(simSize_));
            }
            const int64_t       numSrc = static_cast<int64_t>(mObj.sourcegen.size());
            std::vector<double> h_srcWindow(
                    static_cast<size_t>((windowSize_ + 2) * std::max<int64_t>(1, numSrc)), 0.0);
            for (int64_t i0 = 0; i0 < simSize_; i0 += windowSize_) {
                if (!minOut_) { bar.update(static_cast<float>(i0)); }
                const int64_t i1 = std::min<int64_t>(simSize_, i0 + windowSize_);
                const int64_t w  = i1 - i0;
                if (numSrc > 0) {
                    for (int64_t s = -2; s < w; ++s) {
                        const int64_t stepIdx = i0 + s;
                        const double  t       = (stepIdx >= 0) ? (stepIdx * stepSize_) : 0.0;
                        double*       row     = h_srcWindow.data() + (s + 2) * numSrc;
                        if (stepIdx >= 0) {
                            for (int64_t srcIdx = 0; srcIdx < numSrc; ++srcIdx) {
                                row[srcIdx] = mObj.sourcegen[srcIdx].value(t);
                            }
                        } else {
                            std::fill(row, row + numSrc, 0.0);
                        }
                    }
                }
                if (!cudaSolver_->step_window(i0, i1, numSrc > 0 ? h_srcWindow.data() : nullptr)) {
                    needsTR_ = true;
                    if (!minOut_) {
                        bar.complete();
                        std::cout << "\n";
                    }
                    return;
                }
            }
            std::vector<double> h_xFinal;
            cudaSolver_->download_results(results.mcTraceOut, h_xFinal);
            int64_t curRowOff0 = 0;
            for (const auto& part : partitions_) {
                for (int64_t locR = 0; locR < part.n; ++locR) {
                    x_[part.globalRows[locR]] = h_xFinal[curRowOff0 + locR];
                }
                curRowOff0 += part.n;
                for (int64_t globR : part.traceGlobalRows) {
                    const int32_t slot = results.mcRowToSlot[globR];
                    auto&         dst  = *results.xVector[globR];
                    const double* src  = results.mcTraceOut.data() + static_cast<size_t>(slot) * numKeptSteps_;
                    dst.assign(src, src + numKeptSteps_);
                }
            }
            results.mcRuns         = B;
            results.mcNumRows      = nBaseTraces;
            results.mcNumKeptSteps = numKeptSteps_;
            if (!minOut_) {
                bar.complete();
                std::cout << "\n";
            }
            return;
        }
        cudaSolver_.reset();
    }
#endif

    // Host Batched Monte Carlo Solver (Serial 1T or OpenMP -p across B trials)
    if (verb_ >= 1) {
        std::cout << "JoSIM: Running CPU Batched Monte Carlo Solver (" << B << " trials x " << nParts
                  << " partitions = " << nPartsTotal << " blocks)\n";
    }
    ProgressBar bar;
    if (!minOut_) {
        bar.create_thread();
        bar.set_bar_width(30);
        bar.fill_bar_progress_with("O");
        bar.fill_bar_remainder_with(" ");
        bar.set_status_text(parallel_ ? "Simulating MC (OMP)" : "Simulating MC");
        bar.set_total(static_cast<float>(B));
    }

    const int64_t numSrc = static_cast<int64_t>(mObj.sourcegen.size());

    results.mcTraceOut.assign(static_cast<size_t>(B * nBaseTraces * numKeptSteps_), 0.0);
    bool anyNeedsTR = false;
    bool anySingErr = false;

#ifdef _OPENMP
    const int  nThreads = std::min<int>(omp_get_max_threads(), static_cast<int>(B));
    const bool useOmp   = (nThreads > 1);
#pragma omp parallel for schedule(dynamic, 1) num_threads(nThreads) if (useOmp) reduction(|| : anyNeedsTR, anySingErr)
#endif
    for (int64_t b = 0; b < B; ++b) {
        if (anyNeedsTR || anySingErr) { continue; }
        if (!minOut_ && (!parallel_ || b % 4 == 0)) { bar.update(static_cast<float>(b)); }

        std::vector<Function> trialSrcs = mObj.sourcegen;
        for (const auto& kv : trialScales[b].srcOverrides) {
            if (kv.first >= 0 && kv.first < static_cast<int32_t>(trialSrcs.size())) {
                trialSrcs[kv.first] = kv.second;
            }
        }
        std::vector<double> srcWin(static_cast<size_t>((windowSize_ + 2) * std::max<int64_t>(1, numSrc)), 0.0);

        const int32_t       rowOffB    = static_cast<int32_t>(b * nBaseRows);
        const int32_t       txLineOffB = static_cast<int32_t>(b * nBaseTxLines);
        double*             xPtr       = allXInit.data() - rowOffB + rowOffB; // global index -> allXInit[idx]
        std::vector<double> bTrial(nBaseRows, 0.0);
        std::vector<double> yTrial(nBaseRows, 0.0);
        double*             bPtr = bTrial.data() - rowOffB;
        double*             yPtr = yTrial.data() - rowOffB;

        std::vector<double> txRem1(static_cast<size_t>(std::max<int64_t>(1, nBaseTxLines) * windowSize_), 0.0);
        std::vector<double> txRem2(static_cast<size_t>(std::max<int64_t>(1, nBaseTxLines) * windowSize_), 0.0);

        auto fetch_delayed = [&](const GpuTxLine& tx, int64_t step, int32_t which) -> double {
            const int64_t delayed = tx.loadedSteps + step - tx.k;
            if (delayed < 0) { return 0.0; }
            const int32_t         idx = tx.histOffset + static_cast<int32_t>(delayed % tx.histSize);
            const GpuTxHistEntry& e   = allTxHist[idx];
            double                v   = (which == 0) ? e.v1 : ((which == 1) ? e.v2 : ((which == 2) ? e.i1 : e.i2));
            if (tx.fracDelay > 0.0) {
                double vPrev = 0.0;
                if (delayed >= 1) {
                    const int32_t         idxPrev = tx.histOffset + static_cast<int32_t>((delayed - 1) % tx.histSize);
                    const GpuTxHistEntry& ep      = allTxHist[idxPrev];
                    vPrev = (which == 0) ? ep.v1 : ((which == 1) ? ep.v2 : ((which == 2) ? ep.i1 : ep.i2));
                }
                v = (1.0 - tx.fracDelay) * v + tx.fracDelay * vPrev;
            }
            return v;
        };

        for (int64_t i0 = 0; i0 < simSize_; i0 += windowSize_) {
            if (anyNeedsTR || anySingErr) { break; }
            const int64_t i1 = std::min<int64_t>(simSize_, i0 + windowSize_);
            const int64_t w  = i1 - i0;

            if (numSrc > 0) {
                if (i0 == 0) {
                    std::fill(srcWin.begin(), srcWin.begin() + 2 * numSrc, 0.0);
                } else {
                    std::copy(srcWin.data() + windowSize_ * numSrc,
                              srcWin.data() + (windowSize_ + 2) * numSrc,
                              srcWin.data());
                }
                for (int64_t s = 0; s < w; ++s) {
                    const double t   = (i0 + s) * stepSize_;
                    double*      row = srcWin.data() + (s + 2) * numSrc;
                    for (int64_t srcIdx = 0; srcIdx < numSrc; ++srcIdx) {
                        row[srcIdx] = trialSrcs[srcIdx].value(t);
                    }
                }
            }

            // 1. Precompute remote transmission line delayed history terms for Trial b across [i0, i1)
            for (int64_t tLocal = 0; tLocal < nBaseTxLines; ++tLocal) {
                const GpuTxLine& tx = allTxLines[txLineOffB + tLocal];
                const double     Z0 = tx.z0;
                for (int64_t s = 0; s < w; ++s) {
                    const int64_t i = i0 + s;
                    if (atyp_ == AnalysisType::Voltage) {
                        const double v1k          = fetch_delayed(tx, i, 0);
                        const double v2k          = fetch_delayed(tx, i, 1);
                        const double i1k          = fetch_delayed(tx, i, 2);
                        const double i2k          = fetch_delayed(tx, i, 3);
                        txRem1[tLocal * w + s]    = tx.atten * (Z0 * i2k + v2k);
                        txRem2[tLocal * w + s]    = tx.atten * (Z0 * i1k + v1k);
                    } else {
                        const double c2           = (2.0 * stepSize_ * Z0) / (3.0 * Constants::SIGMA);
                        const double p1k          = fetch_delayed(tx, i, 0);
                        const double p2k          = fetch_delayed(tx, i, 1);
                        const double p1k1         = fetch_delayed(tx, i - 1, 0);
                        const double p2k1         = fetch_delayed(tx, i - 1, 1);
                        const double p1k2         = fetch_delayed(tx, i - 2, 0);
                        const double p2k2         = fetch_delayed(tx, i - 2, 1);
                        const double i1k          = fetch_delayed(tx, i, 2);
                        const double i2k          = fetch_delayed(tx, i, 3);
                        txRem1[tLocal * w + s]    = tx.atten * (c2 * i2k + p2k - (4.0 / 3.0) * p2k1 + (1.0 / 3.0) * p2k2);
                        txRem2[tLocal * w + s]    = tx.atten * (c2 * i1k + p1k - (4.0 / 3.0) * p1k1 + (1.0 / 3.0) * p1k2);
                    }
                }
            }

            // 2. Advance each partition p of Trial b across [i0, i1)
            for (int64_t p = 0; p < nParts; ++p) {
                const GpuPartDesc& part = allParts[b * nParts + p];
                for (int64_t s = 0; s < w; ++s) {
                    const int64_t i          = i0 + s;
                    const bool    checkPhase = (static_cast<double>(i) / static_cast<double>(simSize_) > 0.01);

                    for (int32_t r = 0; r < part.n; ++r) { bPtr[part.rowStart + r] = 0.0; }

                    bool partNeedsLU = false;
                    for (int32_t k = 0; k < part.jjCount; ++k) {
                        GpuJJ&       jj   = allJJs[part.jjStart + k];
                        const double vPos = (jj.posIdx >= 0) ? xPtr[jj.posIdx] : 0.0;
                        const double vNeg = (jj.negIdx >= 0) ? xPtr[jj.negIdx] : 0.0;
                        jj.pn1            = vPos - vNeg;
                        if (i > 0) {
                            if (atyp_ == AnalysisType::Voltage) {
                                jj.vn1 = jj.pn1;
                                jj.pn1 = xPtr[jj.varIdx];
                            } else {
                                jj.vn1 = xPtr[jj.varIdx];
                            }
                        }
                        const double v0 = 2.5 * jj.vn1 - 2.0 * jj.vn2 + 0.5 * jj.vn3;
                        jj.phi0         = (4.0 / 3.0) * jj.pn1 - (1.0 / 3.0) * jj.pn2
                                  + ((2.0 * stepSize_) / (3.0 * Constants::SIGMA)) * v0;
                        if ((b == 0 || !isSweep) && checkPhase
                            && std::abs(jj.phi0 - jj.pn1) > (0.20 * 2.0 * Constants::PI)) {
                            anyNeedsTR = true;
                            break;
                        }
                        if (atyp_ == AnalysisType::Voltage) {
                            bPtr[jj.varIdx]
                                    = Constants::SIGMA
                                      * (-(2.0 / stepSize_) * jj.pn1 + (1.0 / (2.0 * stepSize_)) * jj.pn2);
                        } else {
                            bPtr[jj.varIdx] = (4.0 / 3.0) * jj.pn1 - (1.0 / 3.0) * jj.pn2;
                        }
                        jj.pn4 = jj.pn3;
                        jj.pn3 = jj.pn2;
                        jj.pn2 = jj.pn1;
                        jj.vn6 = jj.vn5;
                        jj.vn5 = jj.vn4;
                        jj.vn4 = jj.vn3;
                        jj.vn3 = jj.vn2;

                        if (jj.rtype == 1) {
                            bool         updated = false;
                            const double absV    = std::abs(v0);
                            if (absV < jj.lowerB) {
                                jj.it = 0.0;
                                if (jj.curNzVal != jj.negInvSubgap) {
                                    jj.curNzVal = jj.negInvSubgap;
                                    updated     = true;
                                }
                            } else if (absV < jj.upperB) {
                                jj.it = jj.lowerB * ((1.0 / jj.r0) - jj.gLarge);
                                if (v0 < 0.0) { jj.it = -jj.it; }
                                if (jj.curNzVal != jj.negInvTrans) {
                                    jj.curNzVal = jj.negInvTrans;
                                    updated     = true;
                                }
                            } else {
                                jj.it = 0.0;
                                if (jj.curNzVal != jj.negInvNormal) {
                                    jj.curNzVal = jj.negInvNormal;
                                    updated     = true;
                                }
                            }
                            if (updated) {
                                allPartNz[jj.nzIdx] = jj.curNzVal;
                                partNeedsLU         = true;
                            }
                        }

                        double ic_sin_phi = 0.0;
                        if (jj.cprLen == 1) {
                            ic_sin_phi += jj.ic * (jj.cpr[0] * std::sin(1.0 * (jj.phi0 - jj.phiOff)));
                        } else {
                            for (int32_t harm = 0; harm < jj.cprLen; ++harm) {
                                ic_sin_phi += jj.ic * (jj.cpr[harm] * std::sin((harm + 1) * (jj.phi0 - jj.phiOff)));
                            }
                        }
                        if (jj.tDep) {
                            ic_sin_phi = JJ::tdep_supercurrent(jj.cpr, jj.cprLen, jj.phi0, jj.phiOff, jj.d, jj.t, jj.del, jj.rn);
                        }
                        bPtr[jj.curIdx] = jj.curNzVal
                                          * (ic_sin_phi - (((2.0 * jj.c) / stepSize_) * jj.vn1)
                                             + ((jj.c / (2.0 * stepSize_)) * jj.vn2) + jj.it);
                        jj.vn2 = jj.vn1;
                    }
                    if (anyNeedsTR) { break; }

                    if (partNeedsLU) {
                        for (int32_t idx = 0; idx < part.luNnz; ++idx) {
                            const int32_t src             = allLuSrcNz[part.luStart + idx];
                            allLuVal[part.luStart + idx]  = (src >= 0) ? allPartNz[src] : 0.0;
                        }
                        for (int32_t r = 0; r < part.n; ++r) {
                            const int32_t rStart = allLuRp[part.rpStart + r];
                            const int32_t rDiag  = allLuDiag[part.rowStart + r];
                            for (int32_t idxL = rStart; idxL < rDiag; ++idxL) {
                                const int32_t colK  = allLuCi[part.luStart + idxL];
                                const int32_t kDiag = allLuDiag[part.rowStart + colK];
                                const int32_t kEndU = allLuRp[part.rpStart + colK + 1];
                                const double  piv   = allLuVal[part.luStart + kDiag];
                                if (piv == 0.0) {
                                    anySingErr = true;
                                    break;
                                }
                                const double mult              = allLuVal[part.luStart + idxL] / piv;
                                allLuVal[part.luStart + idxL]  = mult;
                                int32_t pI                     = idxL + 1;
                                for (int32_t idxU = kDiag + 1; idxU < kEndU; ++idxU) {
                                    const int32_t colU = allLuCi[part.luStart + idxU];
                                    while (allLuCi[part.luStart + pI] < colU) { ++pI; }
                                    allLuVal[part.luStart + pI] -= mult * allLuVal[part.luStart + idxU];
                                }
                            }
                        }
                    }

                    // Current Sources
                    for (int32_t k = 0; k < part.csCount; ++k) {
                        const GpuCS& cs     = allCSs[part.csStart + k];
                        const double srcVal = srcWin[(s + 2) * numSrc + cs.srcIdx] * cs.scale;
                        if (cs.posIdx >= 0) { bPtr[cs.posIdx] -= srcVal; }
                        if (cs.negIdx >= 0) { bPtr[cs.negIdx] += srcVal; }
                    }

                    // Resistors (Phase mode)
                    if (atyp_ == AnalysisType::Phase) {
                        for (int32_t k = 0; k < part.resCount; ++k) {
                            GpuRes&      res  = allRess[part.resStart + k];
                            const double vPos = (res.posIdx >= 0) ? xPtr[res.posIdx] : 0.0;
                            const double vNeg = (res.negIdx >= 0) ? xPtr[res.negIdx] : 0.0;
                            res.pn1           = vPos - vNeg;
                            bPtr[res.curIdx]  = (4.0 / 3.0) * res.pn1 - (1.0 / 3.0) * res.pn2;
                            res.pn2           = res.pn1;
                        }
                    }

                    // Inductors (Voltage mode)
                    if (atyp_ == AnalysisType::Voltage) {
                        for (int32_t k = 0; k < part.indCount; ++k) {
                            const GpuInd& ind = allInds[part.indStart + k];
                            const double  iCur = xPtr[ind.curIdx];
                            double rhs = -(2.0 * ind.L / stepSize_) * iCur + (ind.L / (2.0 * stepSize_)) * ind.In2;
                            for (int32_t m = 0; m < ind.mutCount; ++m) {
                                const GpuMut& mut  = allMuts[ind.mutStart + m];
                                const GpuInd& tInd = allInds[mut.targetIndIdx];
                                rhs += -((2.0 * mut.M) / stepSize_) * xPtr[mut.targetCurIdx]
                                       + (mut.M / (2.0 * stepSize_)) * tInd.In2;
                            }
                            bPtr[ind.curIdx] = rhs;
                        }
                        for (int32_t k = 0; k < part.indCount; ++k) {
                            GpuInd& ind = allInds[part.indStart + k];
                            ind.In2     = xPtr[ind.curIdx];
                        }
                    }

                    // Capacitors
                    for (int32_t k = 0; k < part.capCount; ++k) {
                        GpuCap&      cap  = allCaps[part.capStart + k];
                        const double vPos = (cap.posIdx >= 0) ? xPtr[cap.posIdx] : 0.0;
                        const double vNeg = (cap.negIdx >= 0) ? xPtr[cap.negIdx] : 0.0;
                        cap.pn1           = vPos - vNeg;
                        if (atyp_ == AnalysisType::Voltage) {
                            bPtr[cap.curIdx] = (4.0 / 3.0) * cap.pn1 - (1.0 / 3.0) * cap.pn2;
                        } else {
                            bPtr[cap.curIdx] = (8.0 / 3.0) * cap.pn1 - (22.0 / 9.0) * cap.pn2 + (8.0 / 9.0) * cap.pn3
                                               - (1.0 / 9.0) * cap.pn4;
                            cap.pn4 = cap.pn3;
                            cap.pn3 = cap.pn2;
                        }
                        cap.pn2 = cap.pn1;
                    }

                    // Voltage Sources
                    for (int32_t k = 0; k < part.vsCount; ++k) {
                        GpuVS&       vs     = allVSs[part.vsStart + k];
                        const double srcVal = srcWin[(s + 2) * numSrc + vs.srcIdx] * vs.scale;
                        if (atyp_ == AnalysisType::Voltage) {
                            bPtr[vs.curIdx] = srcVal;
                        } else {
                            const double vPos = (vs.posIdx >= 0) ? xPtr[vs.posIdx] : 0.0;
                            const double vNeg = (vs.negIdx >= 0) ? xPtr[vs.negIdx] : 0.0;
                            vs.pn1            = vPos - vNeg;
                            bPtr[vs.curIdx]   = ((2.0 * stepSize_) / (3.0 * Constants::SIGMA)) * srcVal
                                              + (4.0 / 3.0) * vs.pn1 - (1.0 / 3.0) * vs.pn2;
                            vs.pn2            = vs.pn1;
                        }
                    }

                    // Phase Sources
                    for (int32_t k = 0; k < part.psCount; ++k) {
                        const GpuPS& ps = allPSs[part.psStart + k];
                        const double s0 = srcWin[(s + 2) * numSrc + ps.srcIdx] * ps.scale;
                        if (atyp_ == AnalysisType::Phase) {
                            bPtr[ps.curIdx] = s0;
                        } else {
                            const double s1 = srcWin[(s + 1) * numSrc + ps.srcIdx] * ps.scale;
                            const double s2 = srcWin[s * numSrc + ps.srcIdx] * ps.scale;
                            if (i == 0) {
                                bPtr[ps.curIdx] = (Constants::SIGMA / stepSize_) * (1.5 * s0);
                            } else if (i == 1) {
                                bPtr[ps.curIdx] = (Constants::SIGMA / stepSize_) * (1.5 * s0 - 2.0 * s1);
                            } else {
                                bPtr[ps.curIdx] = (Constants::SIGMA / stepSize_) * (1.5 * s0 - 2.0 * s1 + 0.5 * s2);
                            }
                        }
                    }

                    // CCVS & VCCS (Phase mode)
                    if (atyp_ == AnalysisType::Phase) {
                        for (int32_t k = 0; k < part.ccvsCount; ++k) {
                            GpuCCVS&     ccvs = allCCVSs[part.ccvsStart + k];
                            const double vPos = (ccvs.posIdx >= 0) ? xPtr[ccvs.posIdx] : 0.0;
                            const double vNeg = (ccvs.negIdx >= 0) ? xPtr[ccvs.negIdx] : 0.0;
                            ccvs.pn1          = vPos - vNeg;
                            bPtr[ccvs.curIdx] = (4.0 / 3.0) * ccvs.pn1 - (1.0 / 3.0) * ccvs.pn2;
                            ccvs.pn2          = ccvs.pn1;
                        }
                        for (int32_t k = 0; k < part.vccsCount; ++k) {
                            GpuVCCS&     vccs = allVCCSs[part.vccsStart + k];
                            const double vPos = (vccs.posIdx2 >= 0) ? xPtr[vccs.posIdx2] : 0.0;
                            const double vNeg = (vccs.negIdx2 >= 0) ? xPtr[vccs.negIdx2] : 0.0;
                            vccs.pn1          = vPos - vNeg;
                            bPtr[vccs.curIdx] = (4.0 / 3.0) * vccs.pn1 - (1.0 / 3.0) * vccs.pn2;
                            vccs.pn2          = vccs.pn1;
                        }
                    }

                    // Transmission Line Port Halves
                    for (int32_t k = 0; k < part.txHalfCount; ++k) {
                        const GpuTxHalf& txh    = allTxHalves[part.txHalfStart + k];
                        const int32_t    tLocal = txh.txIdx - txLineOffB;
                        const double     rem
                                = (txh.isPort2 == 0) ? txRem1[tLocal * w + s] : txRem2[tLocal * w + s];
                        if (atyp_ == AnalysisType::Voltage) {
                            bPtr[txh.curIdx] = rem;
                        } else {
                            bPtr[txh.curIdx] = (4.0 / 3.0) * txh.n1 - (1.0 / 3.0) * txh.n2 + rem;
                        }
                    }

                    // Forward substitution: L * y = P * b
                    for (int32_t r = 0; r < part.n; ++r) {
                        double        sum    = bPtr[part.rowStart + allP[part.rowStart + r]];
                        const int32_t rStart = allLuRp[part.rpStart + r];
                        const int32_t rDiag  = allLuDiag[part.rowStart + r];
                        for (int32_t idx = rStart; idx < rDiag; ++idx) {
                            sum -= allLuVal[part.luStart + idx]
                                   * yPtr[part.rowStart + allLuCi[part.luStart + idx]];
                        }
                        yPtr[part.rowStart + r] = sum;
                    }
                    // Backward substitution: U * z = y, x[Q[r]] = z[r]
                    for (int32_t r = part.n - 1; r >= 0; --r) {
                        double        sum   = yPtr[part.rowStart + r];
                        const int32_t rDiag = allLuDiag[part.rowStart + r];
                        const int32_t rEnd  = allLuRp[part.rpStart + r + 1];
                        for (int32_t idx = rDiag + 1; idx < rEnd; ++idx) {
                            sum -= allLuVal[part.luStart + idx]
                                   * yPtr[part.rowStart + allLuCi[part.luStart + idx]];
                        }
                        const double z                              = sum / allLuVal[part.luStart + rDiag];
                        yPtr[part.rowStart + r]                     = z;
                        xPtr[part.rowStart + allQ[part.rowStart + r]] = z;
                    }

                    // Update transmission line circular history and local port phase history
                    for (int32_t k = 0; k < part.txHalfCount; ++k) {
                        GpuTxHalf&       txh  = allTxHalves[part.txHalfStart + k];
                        const GpuTxLine& tx   = allTxLines[txh.txIdx];
                        const double     vPos = (txh.posIdx >= 0) ? xPtr[txh.posIdx] : 0.0;
                        const double     vNeg = (txh.negIdx >= 0) ? xPtr[txh.negIdx] : 0.0;
                        const double     vPort = vPos - vNeg;
                        const double     iPort = xPtr[txh.curIdx];
                        const int32_t    slot
                                = tx.histOffset + static_cast<int32_t>((tx.loadedSteps + i) % tx.histSize);
                        if (txh.isPort2 == 0) {
                            allTxHist[slot].v1 = vPort;
                            allTxHist[slot].i1 = iPort;
                        } else {
                            allTxHist[slot].v2 = vPort;
                            allTxHist[slot].i2 = iPort;
                        }
                        if (atyp_ == AnalysisType::Phase) {
                            txh.n2 = txh.n1;
                            txh.n1 = vPort;
                        }
                    }

                    // Record kept trace outputs
                    const int32_t kSlot = keptSlot_[i];
                    if (kSlot >= 0) {
                        for (int32_t k = 0; k < part.relCount; ++k) {
                            const GpuRelTrace& rt = allRelTraces[part.relStart + k];
                            results.mcTraceOut[static_cast<size_t>(rt.traceSlot) * numKeptSteps_ + kSlot]
                                    = xPtr[rt.localAbsIdx];
                        }
                    }
                }
            }
        }
    }

    if (anySingErr) { Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR); }
    if (anyNeedsTR) {
        needsTR_ = true;
        if (!minOut_) {
            bar.complete();
            std::cout << "\n";
        }
        return;
    }

    // Copy Trial 0 traces into xVector and final state into x_
    int64_t curRowOff0 = 0;
    for (const auto& part : partitions_) {
        for (int64_t locR = 0; locR < part.n; ++locR) {
            x_[part.globalRows[locR]] = allXInit[curRowOff0 + locR];
        }
        curRowOff0 += part.n;
        for (int64_t globR : part.traceGlobalRows) {
            const int32_t slot = results.mcRowToSlot[globR];
            auto&         dst  = *results.xVector[globR];
            const double* src  = results.mcTraceOut.data() + static_cast<size_t>(slot) * numKeptSteps_;
            dst.assign(src, src + numKeptSteps_);
        }
    }
    results.mcRuns         = B;
    results.mcNumRows      = nBaseTraces;
    results.mcNumKeptSteps = numKeptSteps_;

    if (!minOut_) {
        bar.complete();
        std::cout << "\n";
    }
#else
    (void) mObj;
#endif
}

void Simulation::trans_sim_mc_nodal(Matrix& mObj) {
#ifndef SLU
    const int64_t B    = mcRuns_;
    const int64_t N    = static_cast<int64_t>(mObj.rp.size()) - 1;
    const int64_t nRed = nodalNRed_;

    results.timeAxis.clear();
    results.timeAxis.reserve(static_cast<size_t>(numKeptSteps_));
    for (int64_t i = 0; i < simSize_; ++i) {
        if (keptSlot_[i] >= 0) { results.timeAxis.push_back(i * stepSize_); }
    }

    results.mcRowToSlot.assign(static_cast<size_t>(N), -1);
    std::vector<int64_t> traceGlobRows;
    traceGlobRows.reserve(nodalRelTraces_.size());
    if (!mObj.relevantTraces.empty()) {
        for (int64_t globR : mObj.relevantIndices) {
            if (globR >= 0 && globR < N) {
                results.mcRowToSlot[globR] = static_cast<int32_t>(traceGlobRows.size());
                traceGlobRows.push_back(globR);
            }
        }
    } else {
        for (int64_t globR = 0; globR < N; ++globR) {
            results.mcRowToSlot[globR] = static_cast<int32_t>(traceGlobRows.size());
            traceGlobRows.push_back(globR);
        }
    }
    const int64_t nBaseTraces = static_cast<int64_t>(nodalRelTraces_.size());

    std::vector<TrialDeviceScales> trialScales;
    compute_trial_scales(mObj, trialScales);
    const bool isSweep = (input_ != nullptr
                          && ((input_->argSweep && !input_->sweeps.empty())
                              || ((input_->argMargins || input_->argSens) && !input_->marginTargets.empty())));

    const int64_t numSrc = static_cast<int64_t>(mObj.sourcegen.size());

    if (verb_ >= 1) {
        std::cout << "JoSIM: Running Batched Schur-Complement Nodal Solver (" << B << " trials, N = " << N
                  << " -> N_red = " << nRed << ")\n";
    }
    ProgressBar bar;
    if (!minOut_) {
        bar.create_thread();
        bar.set_bar_width(30);
        bar.fill_bar_progress_with("O");
        bar.fill_bar_remainder_with(" ");
        bar.set_status_text(parallel_ ? "Simulating MC Nodal (OMP)" : "Simulating MC Nodal");
        bar.set_total(static_cast<float>(B));
    }

    struct McEvtTraceDesc {
        int32_t relTraceIdx = -1;
        int32_t s1          = -1;
        int32_t s2          = -1;
    };
    std::vector<McEvtTraceDesc> evtTraces;
    if (eventsOnly_) {
        results.mcTraceOut.clear();
        results.mcTraceOut.shrink_to_fit();
        mcEventTrackers_.assign(
                static_cast<size_t>(B), std::vector<InLoopEventTracker>(mObj.relevantTraces.size()));
        for (size_t idx = 0; idx < mObj.relevantTraces.size(); ++idx) {
            const auto& tr = mObj.relevantTraces[idx];
            if (tr.storageType != StorageType::Phase) { continue; }
            McEvtTraceDesc d;
            d.relTraceIdx = static_cast<int32_t>(idx);
            d.s1          = (tr.index1 && *tr.index1 >= 0 && *tr.index1 < N) ? results.mcRowToSlot[*tr.index1] : -1;
            d.s2          = (tr.index2 && *tr.index2 >= 0 && *tr.index2 < N) ? results.mcRowToSlot[*tr.index2] : -1;
            evtTraces.push_back(d);
        }
    } else {
        results.mcTraceOut.assign(static_cast<size_t>(B * nBaseTraces * numKeptSteps_), 0.0);
    }
    bool anyNeedsTR = false;
    bool anySingErr = false;

    const int64_t nJJ  = static_cast<int64_t>(nodalJJs_.size());
    const int64_t nRes = static_cast<int64_t>(nodalRess_.size());
    const int64_t nInd = static_cast<int64_t>(nodalInds_.size());
    const int64_t nCap = static_cast<int64_t>(nodalCaps_.size());
    const int64_t nVS  = static_cast<int64_t>(nodalVSs_.size());
    const int64_t nPS  = static_cast<int64_t>(nodalPSs_.size());
    const int64_t nCS  = static_cast<int64_t>(nodalCSs_.size());
    const int64_t nCC  = static_cast<int64_t>(nodalCCVSs_.size());
    const int64_t nVC  = static_cast<int64_t>(nodalVCCSs_.size());
    const int64_t nTH  = static_cast<int64_t>(nodalTxHalves_.size());

    const std::vector<double> nodalXInit = nodalX_;
    std::vector<double>       trial0FinalNodalX;

#ifdef _OPENMP
    const int  nThreads = std::min<int>(omp_get_max_threads(), static_cast<int>(B));
    const bool useOmp   = (nThreads > 1);
#pragma omp parallel for schedule(dynamic, 1) num_threads(nThreads) if (useOmp) reduction(|| : anyNeedsTR, anySingErr)
#endif
    for (int64_t b = 0; b < B; ++b) {
        if (anyNeedsTR || anySingErr) { continue; }
        if (!minOut_ && (!parallel_ || b % 4 == 0)) { bar.update(static_cast<float>(b)); }

        const auto&         ts      = trialScales[b];
        std::vector<double> trialNz = nodalFixedNz_;
        for (const auto& kv : nodalScaleH_) { trialNz[kv.first] += kv.second; }
        for (const auto& kv : nodalScaleInvH_) { trialNz[kv.first] += kv.second; }

        std::vector<Function> trialSrcs = mObj.sourcegen;
        for (const auto& kv : ts.srcOverrides) {
            if (kv.first >= 0 && kv.first < static_cast<int32_t>(trialSrcs.size())) {
                trialSrcs[kv.first] = kv.second;
            }
        }
        std::vector<double> srcRing(static_cast<size_t>(3 * std::max<int64_t>(1, numSrc)), 0.0);

        std::vector<GpuJJ>            trialJJs       = nodalJJs_;
        std::vector<GpuRes>           trialRess      = nodalRess_;
        std::vector<GpuInd>           trialInds      = nodalInds_;
        std::vector<GpuMut>           trialMuts      = nodalMuts_;
        std::vector<GpuCap>           trialCaps      = nodalCaps_;
        std::vector<GpuVS>            trialVSs       = nodalVSs_;
        std::vector<GpuPS>            trialPSs       = nodalPSs_;
        std::vector<GpuCS>            trialCSs       = nodalCSs_;
        std::vector<GpuCCVS>          trialCCVSs     = nodalCCVSs_;
        std::vector<GpuVCCS>          trialVCCSs     = nodalVCCSs_;
        std::vector<GpuTxHalf>        trialTxHalves  = nodalTxHalves_;
        std::vector<GpuRelTrace>      trialRelTraces = nodalRelTraces_;
        std::vector<TransmissionLine> trialTxLines   = txlines_;

        auto add_stamp = [&](int32_t pp, int32_t qq, int32_t pq, int32_t qp, double g) {
            if (pp >= 0) { trialNz[pp] += g; }
            if (qq >= 0) { trialNz[qq] += g; }
            if (pq >= 0) { trialNz[pq] -= g; }
            if (qp >= 0) { trialNz[qp] -= g; }
        };

        for (size_t jIdx = 0; jIdx < trialJJs.size(); ++jIdx) {
            const auto&  jj      = jjs_[jIdx];
            GpuJJ&       gj      = trialJJs[jIdx];
            const double area    = std::max(1e-30, jj.area_ * ts.jjScale[jIdx]);
            const double icScale = std::max(1e-30, ts.jjIcScale[jIdx]);
            gj.ic                = jj.baseModel_.ic() * area * icScale;
            gj.rn                = jj.baseModel_.rn() / area;
            gj.r0                = (jj.baseModel_.rtype() == 0) ? gj.rn : (jj.baseModel_.r0() / area);
            gj.c                 = jj.baseModel_.c() * area;
            gj.gLarge            = gj.ic / (jj.baseModel_.icFct() * jj.baseModel_.deltaV());
            gj.negInvSubgap      = -(1.0 / (((3.0 * gj.c) / (2.0 * stepSize_)) + (1.0 / gj.r0)));
            gj.negInvNormal      = -(1.0 / (((3.0 * gj.c) / (2.0 * stepSize_)) + (1.0 / gj.rn)));
            gj.negInvTrans       = -(1.0 / (((3.0 * gj.c) / (2.0 * stepSize_)) + gj.gLarge));
            gj.curNzVal          = (gj.rtype == 1) ? gj.negInvSubgap : gj.negInvNormal;
            add_stamp(gj.nzIdxPP, gj.nzIdxQQ, gj.nzIdxPQ, gj.nzIdxQP, gj.gScale * (-1.0 / gj.curNzVal));
        }

        for (const auto& es : nodalRLEdges_) {
            double zR = 0.0;
            for (const auto& rp : es.resParts) {
                const double sc = (rp.first >= 0) ? ts.resScale[rp.first] : 1.0;
                zR += rp.second * sc;
            }
            double zL = 0.0;
            for (const auto& lp : es.indParts) {
                const double sc = (lp.first >= 0) ? ts.indScale[lp.first] : 1.0;
                zL += lp.second * sc;
            }
            const double zTot = std::max(1e-30, zR + zL);
            const double gEff = 1.0 / zTot;
            add_stamp(es.nzIdxPP, es.nzIdxQQ, es.nzIdxPQ, es.nzIdxQP, gEff);
            if (es.nodalResIdx >= 0) {
                trialRess[es.nodalResIdx].g     = gEff;
                trialRess[es.nodalResIdx].alpha = zR / zTot;
            }
            if (es.nodalIndIdx >= 0) {
                double lTot = 0.0;
                for (const auto& lp : es.indLParts) {
                    const double sc = (lp.first >= 0) ? ts.indScale[lp.first] : 1.0;
                    lTot += lp.second * sc;
                }
                trialInds[es.nodalIndIdx].g = gEff;
                trialInds[es.nodalIndIdx].L = lTot;
            }
        }

        for (const auto& cis : nodalCoupledIndStamps_) {
            const double lScale = ts.indScale[cis.origIndIdx];
            if (cis.diagCsrIdx >= 0) { trialNz[cis.diagCsrIdx] += (lScale - 1.0) * cis.diagBaseVal; }
            trialInds[cis.nodalIndIdx].L *= lScale;
        }
        for (const auto& cms : nodalCoupledMutStamps_) {
            const double mScale
                    = std::sqrt(std::max(0.0, ts.indScale[cms.origIndIdx1] * ts.indScale[cms.origIndIdx2]));
            if (cms.csrIdx >= 0) { trialNz[cms.csrIdx] += (mScale - 1.0) * cms.baseVal; }
            trialMuts[cms.nodalMutIdx].M *= mScale;
        }

        for (size_t cIdx = 0; cIdx < trialCaps.size(); ++cIdx) {
            const auto&  cs   = nodalCapStamps_[cIdx];
            const double gCap = cs.g0 * ts.capScale[cIdx];
            trialCaps[cIdx].g = gCap;
            add_stamp(cs.nzIdxPP, cs.nzIdxQQ, cs.nzIdxPQ, cs.nzIdxQP, gCap);
        }

        for (size_t thIdx = 0; thIdx < trialTxHalves.size(); ++thIdx) {
            const auto& tsTx = nodalTxStamps_[thIdx];
            trialTxHalves[thIdx].g = tsTx.g0;
            add_stamp(tsTx.nzIdxPP, tsTx.nzIdxQQ, tsTx.nzIdxPQ, tsTx.nzIdxQP, tsTx.g0);
        }

        for (size_t vIdx = 0; vIdx < trialVSs.size(); ++vIdx) { trialVSs[vIdx].scale = ts.vsScale[vIdx]; }
        for (size_t pIdx = 0; pIdx < trialPSs.size(); ++pIdx) { trialPSs[pIdx].scale = ts.psScale[pIdx]; }
        for (size_t cIdx = 0; cIdx < trialCSs.size(); ++cIdx) { trialCSs[cIdx].scale = ts.csScale[cIdx]; }

        for (size_t tIdx = 0; tIdx < trialRelTraces.size(); ++tIdx) {
            GpuRelTrace& tr = trialRelTraces[tIdx];
            if (tr.traceType == 3 && tIdx < nodalRelTraceRefs_.size()) {
                const auto& ref = nodalRelTraceRefs_[tIdx];
                if (ref.devKind == 1 && ref.devIdx >= 0) {
                    tr.gBranch = trialRess[ref.devIdx].g;
                } else if (ref.devKind == 2 && ref.devIdx >= 0) {
                    tr.gBranch = trialInds[ref.devIdx].g;
                } else if (ref.devKind == 3 && ref.devIdx >= 0) {
                    tr.gBranch = trialCaps[ref.devIdx].g;
                } else if (ref.devKind == 4 && ref.devIdx >= 0) {
                    tr.gBranch = trialTxHalves[ref.devIdx].g;
                }
            }
        }

        klu_l_common   trialCommon = CommonRed_;
        klu_l_numeric* trialNum
                = klu_l_factor(nodalRp_.data(), nodalCi_.data(), trialNz.data(), SymbolicRed_, &trialCommon);
        if (!trialNum || trialCommon.status != KLU_OK) {
            if (trialNum) { klu_l_free_numeric(&trialNum, &trialCommon); }
            anySingErr = true;
            continue;
        }

        bool needTrialB = (nTH > 0) || (atyp_ == AnalysisType::Voltage && nInd > 0);
        if (!eventsOnly_) {
            for (const auto& tr : trialRelTraces) {
                if (tr.traceType == 1 || tr.traceType == 2 || tr.traceType == 3) {
                    needTrialB = true;
                    break;
                }
            }
        }
        const size_t        stateSize = needTrialB ? std::max<size_t>(mObj.rp.size(), x_.size()) : 0;
        std::vector<double> trialB(stateSize, 0.0);
        std::vector<double> trialX      = (atyp_ == AnalysisType::Voltage && nInd > 0) ? x_ : std::vector<double>();
        std::vector<double> jjBVar(static_cast<size_t>(nJJ), 0.0);
        std::vector<double> trialNodalX = nodalXInit;
        std::vector<double> trialNodalB(static_cast<size_t>(nRed), 0.0);

        constexpr int32_t   TILE_K = 64;
        std::vector<double> traceTile(
                eventsOnly_ ? 0 : static_cast<size_t>(nBaseTraces * TILE_K), 0.0);
        int32_t             tileStartSlot = 0;
        int32_t             tileCount     = 0;
        std::vector<double> stepTraceVals(eventsOnly_ ? static_cast<size_t>(nBaseTraces) : 0, 0.0);
        if (eventsOnly_) {
            auto& trialTrackers = mcEventTrackers_[b];
            for (const auto& ed : evtTraces) {
                auto& trk   = trialTrackers[ed.relTraceIdx];
                trk.traceId = ed.relTraceIdx;
                trk.sign    = 1;
                trk.init_metrics(eventMetrics_);
            }
        }

        auto read_nx = [&](int32_t idx) -> double {
            if (idx >= 0) { return trialNodalX[idx]; }
            if (idx <= -2) { return trialNodalX[-idx - 2]; }
            return 0.0;
        };

        for (int64_t i = 0; i < simSize_; ++i) {
            if (anyNeedsTR || anySingErr) { break; }
            const bool checkPhase = (static_cast<double>(i) / static_cast<double>(simSize_) > 0.01);
            std::fill(trialNodalB.begin(), trialNodalB.end(), 0.0);

            bool stepNeedsRLU = false;
            bool stepNeedsTR  = false;

            for (int64_t jIdx = 0; jIdx < nJJ; ++jIdx) {
                GpuJJ& gj  = trialJJs[jIdx];
                double pn1 = read_nx(gj.posIdx) - read_nx(gj.negIdx);
                double vn1 = gj.vn1;
                if (i > 0) {
                    if (atyp_ == AnalysisType::Voltage) {
                        vn1 = pn1;
                        pn1 = gj.gVar * (pn1 - jjBVar[jIdx]);
                    } else {
                        vn1 = gj.gVar * (pn1 - jjBVar[jIdx]);
                    }
                }
                gj.pn1            = pn1;
                gj.vn1            = vn1;
                const double v0   = (5.0 / 2.0) * vn1 - 2.0 * gj.vn2 + (1.0 / 2.0) * gj.vn3;
                const double phi0 = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gj.pn2
                                    + ((1.0 / Constants::SIGMA) * ((2.0 * stepSize_) / 3.0)) * v0;
                gj.phi0           = phi0;
                if ((b == 0 || !isSweep) && checkPhase && std::abs(phi0 - pn1) > (0.20 * 2.0 * Constants::PI)) {
                    stepNeedsTR = true;
                    break;
                }
                double bVar = 0.0;
                if (atyp_ == AnalysisType::Voltage) {
                    bVar = Constants::SIGMA * (-(2.0 / stepSize_) * pn1 + (1.0 / (2.0 * stepSize_)) * gj.pn2);
                } else {
                    bVar = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gj.pn2;
                }
                jjBVar[jIdx] = bVar;
                if (needTrialB) { trialB[gj.varIdx] = bVar; }
                gj.pn4            = gj.pn3;
                gj.pn3            = gj.pn2;
                gj.pn2            = pn1;
                gj.vn6            = gj.vn5;
                gj.vn5            = gj.vn4;
                gj.vn4            = gj.vn3;
                gj.vn3            = gj.vn2;

                if (gj.rtype == 1) {
                    bool         updated = false;
                    const double absV    = std::abs(v0);
                    double       newNz   = gj.curNzVal;
                    if (absV < gj.lowerB) {
                        gj.it = 0.0;
                        if (gj.curNzVal != gj.negInvSubgap) {
                            newNz   = gj.negInvSubgap;
                            updated = true;
                        }
                    } else if (absV < gj.upperB) {
                        gj.it = gj.lowerB * ((1.0 / gj.r0) - gj.gLarge);
                        if (v0 < 0.0) { gj.it = -gj.it; }
                        if (gj.curNzVal != gj.negInvTrans) {
                            newNz   = gj.negInvTrans;
                            updated = true;
                        }
                    } else {
                        gj.it = 0.0;
                        if (gj.curNzVal != gj.negInvNormal) {
                            newNz   = gj.negInvNormal;
                            updated = true;
                        }
                    }
                    if (updated) {
                        const double oldG   = -gj.gScale / gj.curNzVal;
                        const double newG   = -gj.gScale / newNz;
                        const double deltaG = newG - oldG;
                        gj.curNzVal         = newNz;
                        if (gj.nzIdxPP >= 0) { trialNz[gj.nzIdxPP] += deltaG; }
                        if (gj.nzIdxQQ >= 0) { trialNz[gj.nzIdxQQ] += deltaG; }
                        if (gj.nzIdxPQ >= 0) { trialNz[gj.nzIdxPQ] -= deltaG; }
                        if (gj.nzIdxQP >= 0) { trialNz[gj.nzIdxQP] -= deltaG; }
                        stepNeedsRLU = true;
                    }
                }

                double ic_sin_phi = 0.0;
                if (gj.cprLen == 1) {
                    ic_sin_phi = gj.ic * (gj.cpr[0] * std::sin(phi0 - gj.phiOff));
                } else {
                    for (int harm = 0; harm < gj.cprLen; ++harm) {
                        ic_sin_phi += gj.ic * (gj.cpr[harm] * std::sin((harm + 1) * (phi0 - gj.phiOff)));
                    }
                }
                double bCur = 0.0;
                if (gj.tDep != 0) {
                    ic_sin_phi = JJ::tdep_supercurrent(gj.cpr, gj.cprLen, phi0, gj.phiOff, gj.d, gj.t, gj.del, gj.rn);
                }
                bCur = gj.curNzVal
                       * (ic_sin_phi - (((2.0 * gj.c) / stepSize_) * vn1)
                          + ((gj.c / (2.0 * stepSize_)) * gj.vn2) + gj.it);
                if (needTrialB) { trialB[gj.curIdx] = bCur; }
                gj.vn2            = vn1;
                const double gCur = -1.0 / gj.curNzVal;
                const double gJ   = gj.gScale * gCur;
                const double jJJ  = (atyp_ == AnalysisType::Voltage) ? (gCur * bCur) : (gCur * bCur + gJ * bVar);
                if (gj.posIdx >= 0) { trialNodalB[gj.posIdx] += jJJ; }
                if (gj.negIdx >= 0) { trialNodalB[gj.negIdx] -= jJJ; }
            }

            if (stepNeedsTR) {
                anyNeedsTR = true;
                break;
            }
            if (stepNeedsRLU) {
                int64_t ok = klu_l_refactor(
                        nodalRp_.data(), nodalCi_.data(), trialNz.data(), SymbolicRed_, trialNum, &trialCommon);
                if (!ok) {
                    klu_l_free_numeric(&trialNum, &trialCommon);
                    trialNum = klu_l_factor(
                            nodalRp_.data(), nodalCi_.data(), trialNz.data(), SymbolicRed_, &trialCommon);
                    if (!trialNum || trialCommon.status != KLU_OK) {
                        anySingErr = true;
                        break;
                    }
                }
            }

            // Resistors (Phase mode)
            if (atyp_ == AnalysisType::Phase) {
                for (int64_t rIdx = 0; rIdx < nRes; ++rIdx) {
                    GpuRes&      gr    = trialRess[rIdx];
                    const double vDiff = read_nx(gr.posIdx) - read_nx(gr.negIdx);
                    const double pn1   = gr.alpha * vDiff + (1.0 - gr.alpha) * gr.pn1;
                    const double bRes  = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gr.pn2;
                    if (needTrialB) { trialB[gr.curIdx] = bRes; }
                    gr.pn2             = pn1;
                    gr.pn1             = bRes;
                    const double jRes  = gr.g * bRes;
                    if (gr.posIdx >= 0) { trialNodalB[gr.posIdx] += jRes; }
                    if (gr.negIdx >= 0) { trialNodalB[gr.negIdx] -= jRes; }
                }
            }

            // Inductors (Voltage mode)
            if (atyp_ == AnalysisType::Voltage) {
                const double h = stepSize_;
                for (int64_t lIdx = 0; lIdx < nInd; ++lIdx) {
                    GpuInd&      gi    = trialInds[lIdx];
                    const double iPrev = (gi.g > 0.0) ? trialX[gi.curIdx] : trialNodalX[gi.curIdx];
                    double       bVal  = -(2.0 * gi.L / h) * iPrev + (gi.L / (2.0 * h)) * gi.In2;
                    if (gi.g > 0.0) {
                        trialB[gi.curIdx] = bVal;
                        const double jInd = gi.g * bVal;
                        if (gi.posIdx >= 0) { trialNodalB[gi.posIdx] += jInd; }
                        if (gi.negIdx >= 0) { trialNodalB[gi.negIdx] -= jInd; }
                    } else {
                        for (int32_t m = gi.mutStart; m < gi.mutStart + gi.mutCount; ++m) {
                            const GpuMut& gm    = trialMuts[m];
                            const GpuInd& other = trialInds[gm.targetIndIdx];
                            const double  oPrev = (other.g > 0.0) ? trialX[other.curIdx] : trialNodalX[other.curIdx];
                            bVal               += -(2.0 * gm.M / h) * oPrev + (gm.M / (2.0 * h)) * other.In2;
                        }
                        trialNodalB[gi.curIdx] = bVal;
                    }
                }
                for (int64_t lIdx = 0; lIdx < nInd; ++lIdx) {
                    GpuInd& gi = trialInds[lIdx];
                    gi.In4     = gi.In3;
                    gi.In3     = gi.In2;
                    gi.In2     = (gi.g > 0.0) ? trialX[gi.curIdx] : trialNodalX[gi.curIdx];
                }
            }

            // Capacitors
            for (int64_t cIdx = 0; cIdx < nCap; ++cIdx) {
                GpuCap&      gc   = trialCaps[cIdx];
                const double pn1  = read_nx(gc.posIdx) - read_nx(gc.negIdx);
                double       bCap = 0.0;
                if (atyp_ == AnalysisType::Voltage) {
                    bCap = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gc.pn2;
                } else {
                    bCap   = (8.0 / 3.0) * pn1 - (22.0 / 9.0) * gc.pn2 + (8.0 / 9.0) * gc.pn3 - (1.0 / 9.0) * gc.pn4;
                    gc.pn4 = gc.pn3;
                    gc.pn3 = gc.pn2;
                }
                gc.pn2            = pn1;
                gc.pn1            = pn1;
                if (needTrialB) { trialB[gc.curIdx] = bCap; }
                const double jCap = gc.g * bCap;
                if (gc.posIdx >= 0) { trialNodalB[gc.posIdx] += jCap; }
                if (gc.negIdx >= 0) { trialNodalB[gc.negIdx] -= jCap; }
            }

            const double* srcRow0 = srcRing.data() + (i % 3) * numSrc;
            const double* srcRow1 = (i >= 1) ? (srcRing.data() + ((i - 1) % 3) * numSrc) : nullptr;
            const double* srcRow2 = (i >= 2) ? (srcRing.data() + ((i - 2) % 3) * numSrc) : nullptr;
            if (numSrc > 0) {
                const double t    = i * stepSize_;
                double*      rCur = srcRing.data() + (i % 3) * numSrc;
                for (int64_t srcIdx = 0; srcIdx < numSrc; ++srcIdx) {
                    rCur[srcIdx] = trialSrcs[srcIdx].value(t);
                }
            }

            // Current Sources
            for (int64_t cIdx = 0; cIdx < nCS; ++cIdx) {
                const GpuCS& cs     = trialCSs[cIdx];
                const double srcVal = srcRow0[cs.srcIdx] * cs.scale;
                if (cs.posIdx >= 0) { trialNodalB[cs.posIdx] -= srcVal; }
                if (cs.negIdx >= 0) { trialNodalB[cs.negIdx] += srcVal; }
            }

            // Voltage Sources
            for (int64_t vIdx = 0; vIdx < nVS; ++vIdx) {
                GpuVS&       vs     = trialVSs[vIdx];
                const double srcVal = srcRow0[vs.srcIdx] * vs.scale;
                if (atyp_ == AnalysisType::Voltage) {
                    trialNodalB[vs.curIdx] = srcVal;
                } else {
                    const double pn1       = read_nx(vs.posIdx) - read_nx(vs.negIdx);
                    trialNodalB[vs.curIdx] = ((2.0 * stepSize_) / (3.0 * Constants::SIGMA)) * srcVal
                                             + (4.0 / 3.0) * pn1 - (1.0 / 3.0) * vs.pn2;
                    vs.pn2 = pn1;
                    vs.pn1 = pn1;
                }
            }

            // Phase Sources
            for (int64_t pIdx = 0; pIdx < nPS; ++pIdx) {
                const GpuPS& ps = trialPSs[pIdx];
                const double s0 = srcRow0[ps.srcIdx] * ps.scale;
                if (atyp_ == AnalysisType::Phase) {
                    trialNodalB[ps.curIdx] = s0;
                } else {
                    const double s1 = srcRow1 ? (srcRow1[ps.srcIdx] * ps.scale) : 0.0;
                    const double s2 = srcRow2 ? (srcRow2[ps.srcIdx] * ps.scale) : 0.0;
                    if (i == 0) {
                        trialNodalB[ps.curIdx] = (Constants::SIGMA / stepSize_) * ((3.0 / 2.0) * s0);
                    } else if (i == 1) {
                        trialNodalB[ps.curIdx] = (Constants::SIGMA / stepSize_) * ((3.0 / 2.0) * s0 - 2.0 * s1);
                    } else {
                        trialNodalB[ps.curIdx]
                                = (Constants::SIGMA / stepSize_) * ((3.0 / 2.0) * s0 - 2.0 * s1 + 0.5 * s2);
                    }
                }
            }

            // CCVS & VCCS (Phase mode)
            if (atyp_ == AnalysisType::Phase) {
                for (int64_t idx = 0; idx < nCC; ++idx) {
                    GpuCCVS&     cc        = trialCCVSs[idx];
                    const double pn1       = read_nx(cc.posIdx) - read_nx(cc.negIdx);
                    trialNodalB[cc.curIdx] = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * cc.pn2;
                    cc.pn2                 = pn1;
                    cc.pn1                 = pn1;
                }
                for (int64_t idx = 0; idx < nVC; ++idx) {
                    GpuVCCS&     vc        = trialVCCSs[idx];
                    const double pn1       = read_nx(vc.posIdx2) - read_nx(vc.negIdx2);
                    trialNodalB[vc.curIdx] = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * vc.pn2;
                    vc.pn2                 = pn1;
                    vc.pn1                 = pn1;
                }
            }

            // Transmission Lines
            for (int64_t thIdx = 0; thIdx < nTH; ++thIdx) {
                const GpuTxHalf& th      = trialTxHalves[thIdx];
                const auto&      tx      = trialTxLines[th.txIdx];
                const double     Z       = tx.netlistInfo.value_;
                const int64_t    k       = tx.timestepDelay_;
                const int64_t    hSize   = tx.histSize_;
                const double     cZPhi   = (Z / Constants::SIGMA) * ((2.0 * stepSize_) / 3.0);
                const auto&      hist    = tx.hist_;
                const double     alpha   = tx.fracDelay_;
                const double     oma     = 1.0 - alpha;
                const int64_t    effStep = tx.loadedSteps_ + i;
                double           rem     = 0.0;
                if (effStep >= k) {
                    const int64_t m = effStep - k;
                    if (alpha > 0.0) {
                        auto interp_v1 = [&](int64_t idx) -> double {
                            if (idx < 0) { return 0.0; }
                            const double s0 = hist[idx % hSize].v1;
                            const double s1 = (idx >= 1) ? hist[(idx - 1) % hSize].v1 : 0.0;
                            return oma * s0 + alpha * s1;
                        };
                        auto interp_v2 = [&](int64_t idx) -> double {
                            if (idx < 0) { return 0.0; }
                            const double s0 = hist[idx % hSize].v2;
                            const double s1 = (idx >= 1) ? hist[(idx - 1) % hSize].v2 : 0.0;
                            return oma * s0 + alpha * s1;
                        };
                        auto interp_i1 = [&](int64_t idx) -> double {
                            if (idx < 0) { return 0.0; }
                            const double s0 = hist[idx % hSize].i1;
                            const double s1 = (idx >= 1) ? hist[(idx - 1) % hSize].i1 : 0.0;
                            return oma * s0 + alpha * s1;
                        };
                        auto interp_i2 = [&](int64_t idx) -> double {
                            if (idx < 0) { return 0.0; }
                            const double s0 = hist[idx % hSize].i2;
                            const double s1 = (idx >= 1) ? hist[(idx - 1) % hSize].i2 : 0.0;
                            return oma * s0 + alpha * s1;
                        };
                        if (th.isPort2 == 0) {
                            const double nk_2 = interp_v2(m);
                            const double I2nk = interp_i2(m);
                            if (atyp_ == AnalysisType::Voltage) {
                                rem = Z * I2nk + nk_2;
                            } else {
                                rem = cZPhi * I2nk + nk_2 - (4.0 / 3.0) * interp_v2(m - 1)
                                      + (1.0 / 3.0) * interp_v2(m - 2);
                            }
                        } else {
                            const double nk_1 = interp_v1(m);
                            const double I1nk = interp_i1(m);
                            if (atyp_ == AnalysisType::Voltage) {
                                rem = Z * I1nk + nk_1;
                            } else {
                                rem = cZPhi * I1nk + nk_1 - (4.0 / 3.0) * interp_v1(m - 1)
                                      + (1.0 / 3.0) * interp_v1(m - 2);
                            }
                        }
                    } else {
                        const auto& h_k = hist[m % hSize];
                        if (th.isPort2 == 0) {
                            if (atyp_ == AnalysisType::Voltage) {
                                rem = Z * h_k.i2 + h_k.v2;
                            } else if (effStep == k) {
                                rem = cZPhi * h_k.i2 + h_k.v2;
                            } else if (effStep == k + 1) {
                                rem = cZPhi * h_k.i2 + h_k.v2 - (4.0 / 3.0) * hist[(m - 1) % hSize].v2;
                            } else {
                                rem = cZPhi * h_k.i2 + h_k.v2 - (4.0 / 3.0) * hist[(m - 1) % hSize].v2
                                      + (1.0 / 3.0) * hist[(m - 2) % hSize].v2;
                            }
                        } else {
                            if (atyp_ == AnalysisType::Voltage) {
                                rem = Z * h_k.i1 + h_k.v1;
                            } else if (effStep == k) {
                                rem = cZPhi * h_k.i1 + h_k.v1;
                            } else if (effStep == k + 1) {
                                rem = cZPhi * h_k.i1 + h_k.v1 - (4.0 / 3.0) * hist[(m - 1) % hSize].v1;
                            } else {
                                rem = cZPhi * h_k.i1 + h_k.v1 - (4.0 / 3.0) * hist[(m - 1) % hSize].v1
                                      + (1.0 / 3.0) * hist[(m - 2) % hSize].v1;
                            }
                        }
                    }
                }
                double bTx = rem * tx.atten_;
                if (atyp_ == AnalysisType::Phase) { bTx += (4.0 / 3.0) * th.n1 - (1.0 / 3.0) * th.n2; }
                trialB[th.curIdx] = bTx;
                const double jTx  = th.g * bTx;
                if (th.posIdx >= 0) { trialNodalB[th.posIdx] += jTx; }
                if (th.negIdx >= 0) { trialNodalB[th.negIdx] -= jTx; }
            }

            std::copy(trialNodalB.begin(), trialNodalB.end(), trialNodalX.begin());
            const int64_t ok
                    = klu_l_tsolve(SymbolicRed_, trialNum, nodalNRed_, 1, trialNodalX.data(), &trialCommon);
            if (!ok) {
                anySingErr = true;
                break;
            }

            if (atyp_ == AnalysisType::Voltage) {
                for (int64_t lIdx = 0; lIdx < nInd; ++lIdx) {
                    const GpuInd& gi = trialInds[lIdx];
                    if (gi.g > 0.0) {
                        const double vDiff = read_nx(gi.posIdx) - read_nx(gi.negIdx);
                        trialX[gi.curIdx]  = gi.g * (vDiff - trialB[gi.curIdx]);
                    }
                }
            }

            for (int64_t thIdx = 0; thIdx < nTH; ++thIdx) {
                GpuTxHalf&    th    = trialTxHalves[thIdx];
                auto&         tx    = trialTxLines[th.txIdx];
                const double  vPort = read_nx(th.posIdx) - read_nx(th.negIdx);
                const double  iPort = th.g * (vPort - trialB[th.curIdx]);
                const int64_t slot  = (tx.loadedSteps_ + i) % tx.histSize_;
                if (th.isPort2 == 0) {
                    tx.hist_[slot].v1 = vPort;
                    tx.hist_[slot].i1 = iPort;
                } else {
                    tx.hist_[slot].v2 = vPort;
                    tx.hist_[slot].i2 = iPort;
                }
                if (atyp_ == AnalysisType::Phase) {
                    th.n2 = th.n1;
                    th.n1 = vPort;
                }
            }

            const int32_t kSlot = keptSlot_[i];
            if (kSlot >= 0) {
                const int32_t localK = kSlot - tileStartSlot;
                for (int64_t tIdx = 0; tIdx < nBaseTraces; ++tIdx) {
                    const GpuRelTrace& tr  = trialRelTraces[tIdx];
                    double             val = 0.0;
                    if (tr.traceType == 0) {
                        val = (tr.localAbsIdx >= 0 && tr.localAbsIdx < nRed) ? trialNodalX[tr.localAbsIdx] : 0.0;
                    } else {
                        const double vDiff = read_nx(tr.posIdx) - read_nx(tr.negIdx);
                        if (tr.traceType == 1) {
                            const GpuJJ& jj = trialJJs[tr.jjIdx];
                            val             = jj.gVar * (vDiff - trialB[jj.varIdx]);
                        } else if (tr.traceType == 2) {
                            const GpuJJ& jj   = trialJJs[tr.jjIdx];
                            const double gCur = -1.0 / jj.curNzVal;
                            const double gJ   = jj.gScale * gCur;
                            const double jJJ  = (atyp_ == AnalysisType::Voltage)
                                                        ? (gCur * trialB[jj.curIdx])
                                                        : (gCur * trialB[jj.curIdx] + gJ * trialB[jj.varIdx]);
                            val               = gJ * vDiff - jJJ;
                        } else if (tr.traceType == 3) {
                            val = tr.gBranch * (vDiff - trialB[tr.localAbsIdx]);
                        } else if (tr.traceType == 4) {
                            val = vDiff;
                        }
                    }
                    if (eventsOnly_) {
                        stepTraceVals[tIdx] = val;
                    } else {
                        traceTile[static_cast<size_t>(tIdx) * TILE_K + localK] = val;
                    }
                }
                if (eventsOnly_) {
                    auto&        trialTrackers = mcEventTrackers_[b];
                    const double tCur          = results.timeAxis[kSlot];
                    for (const auto& ed : evtTraces) {
                        const double phi = (ed.s1 >= 0 ? stepTraceVals[ed.s1] : 0.0)
                                           - (ed.s2 >= 0 ? stepTraceVals[ed.s2] : 0.0);
                        trialTrackers[ed.relTraceIdx].step(tCur, phi, eventMetrics_);
                    }
                } else {
                    ++tileCount;
                    if (tileCount == TILE_K || kSlot + 1 == numKeptSteps_) {
                        double* baseDst = results.mcTraceOut.data()
                                          + static_cast<size_t>(b * nBaseTraces) * numKeptSteps_ + tileStartSlot;
                        for (int64_t tIdx = 0; tIdx < nBaseTraces; ++tIdx) {
                            std::memcpy(baseDst + static_cast<size_t>(tIdx) * numKeptSteps_,
                                        traceTile.data() + static_cast<size_t>(tIdx) * TILE_K,
                                        static_cast<size_t>(tileCount) * sizeof(double));
                        }
                        tileStartSlot = kSlot + 1;
                        tileCount     = 0;
                    }
                }
            }
        }

        if (eventsOnly_ && !anyNeedsTR && !anySingErr) {
            auto& trialTrackers = mcEventTrackers_[b];
            for (const auto& ed : evtTraces) {
                trialTrackers[ed.relTraceIdx].finalize(eventMetrics_);
            }
        }
        if (b == 0 && !anyNeedsTR && !anySingErr) {
            trial0FinalNodalX = trialNodalX;
        }
        klu_l_free_numeric(&trialNum, &trialCommon);
    }

    if (anySingErr) { Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR); }
    if (anyNeedsTR) {
        needsTR_ = true;
        if (!minOut_) {
            bar.complete();
            std::cout << "\n";
        }
        return;
    }
    if (!trial0FinalNodalX.empty()) {
        nodalX_ = std::move(trial0FinalNodalX);
    }

    if (!eventsOnly_) {
        for (size_t tIdx = 0; tIdx < traceGlobRows.size(); ++tIdx) {
            const int64_t globR = traceGlobRows[tIdx];
            if (globR >= 0 && globR < static_cast<int64_t>(results.xVector.size()) && results.xVector[globR]) {
                const double* src = results.mcTraceOut.data() + tIdx * static_cast<size_t>(numKeptSteps_);
                results.xVector[globR]->assign(src, src + numKeptSteps_);
            }
        }
    }
    results.mcRuns         = B;
    results.mcNumRows      = nBaseTraces;
    results.mcNumKeptSteps = numKeptSteps_;

    if (!minOut_) {
        bar.complete();
        std::cout << "\n";
    }
#else
    (void) mObj;
#endif
}

void Simulation::trans_sim_gpu_windowed(Matrix& mObj) {
#if defined(JOSIM_CUDA) && !defined(SLU)
    results.timeAxis.clear();
    results.timeAxis.reserve(static_cast<size_t>(numKeptSteps_));
    for (int64_t i = 0; i < simSize_; ++i) {
        if (keptSlot_[i] >= 0) { results.timeAxis.push_back(i * stepSize_); }
    }

    ProgressBar bar;
    if (!minOut_) {
        bar.create_thread();
        bar.set_bar_width(30);
        bar.fill_bar_progress_with("O");
        bar.fill_bar_remainder_with(" ");
        bar.set_status_text("Simulating (GPU)");
        bar.set_total(static_cast<float>(simSize_));
    }

    const int64_t       numSrc = static_cast<int64_t>(mObj.sourcegen.size());
    std::vector<double> h_srcWindow(static_cast<size_t>((windowSize_ + 2) * std::max<int64_t>(1, numSrc)), 0.0);

    for (int64_t i0 = 0; i0 < simSize_; i0 += windowSize_) {
        if (!minOut_) { bar.update(static_cast<float>(i0)); }
        const int64_t i1 = std::min<int64_t>(simSize_, i0 + windowSize_);
        const int64_t w  = i1 - i0;

        if (numSrc > 0) {
            for (int64_t s = -2; s < w; ++s) {
                const int64_t stepIdx = i0 + s;
                const double  t       = (stepIdx >= 0) ? (stepIdx * stepSize_) : 0.0;
                double*       row     = h_srcWindow.data() + (s + 2) * numSrc;
                if (stepIdx >= 0) {
                    for (int64_t srcIdx = 0; srcIdx < numSrc; ++srcIdx) {
                        row[srcIdx] = mObj.sourcegen[srcIdx].value(t);
                    }
                } else {
                    std::fill(row, row + numSrc, 0.0);
                }
            }
        }

        if (!cudaSolver_->step_window(i0, i1, numSrc > 0 ? h_srcWindow.data() : nullptr)) {
            needsTR_ = true;
            if (!minOut_) {
                bar.complete();
                std::cout << "\n";
            }
            return;
        }
    }

    std::vector<double> h_traceOut;
    std::vector<double> h_xFinal;
    cudaSolver_->download_results(h_traceOut, h_xFinal);

    int64_t curRowOff = 0;
    int64_t traceSlot = 0;
    for (const auto& part : partitions_) {
        for (int64_t locR = 0; locR < part.n; ++locR) {
            x_[part.globalRows[locR]] = h_xFinal[curRowOff + locR];
        }
        curRowOff += part.n;
        for (int64_t globR : part.traceGlobalRows) {
            auto&        dst = *results.xVector[globR];
            const double* src = h_traceOut.data() + traceSlot * numKeptSteps_;
            dst.assign(src, src + numKeptSteps_);
            ++traceSlot;
        }
    }

    if (!minOut_) {
        bar.complete();
        std::cout << "\n";
    }
#else
    (void) mObj;
#endif
}

void Simulation::trans_sim_gpu_monolithic(Matrix& mObj) {
#if defined(JOSIM_CUDA) && !defined(SLU)
    results.timeAxis.clear();
    results.timeAxis.reserve(useDecimation_ ? results.printIndices.size() * 3 : simSize_);
    ProgressBar bar;
    if (!minOut_) {
        bar.create_thread();
        bar.set_bar_width(30);
        bar.fill_bar_progress_with("O");
        bar.fill_bar_remainder_with(" ");
        bar.set_status_text("Simulating (GPU Mono)");
        bar.set_total(static_cast<float>(simSize_));
    }
    const bool                             hasRelevantTraces = !mObj.relevantTraces.empty();
    std::vector<std::pair<int32_t, double>> changedNz;
    for (int64_t i = 0; i < simSize_; ++i) {
        double step = i * stepSize_;
        if (!minOut_) { bar.update(static_cast<float>(i)); }

        if (!cudaSolver_->step_monolithic_devices(i, x_.data(), b_.data(), changedNz)) {
            needsTR_ = true;
            if (!minOut_) {
                bar.complete();
                std::cout << "\n";
            }
            return;
        }
        if (!changedNz.empty()) {
            for (const auto& kv : changedNz) { mObj.nz[kv.first] = kv.second; }
            refactor_lu(mObj);
        }

        handle_cs(mObj, step, i);
        handle_vs(mObj, i, step, 1.0);
        handle_ps(mObj, i, step, 1.0);
        handle_ccvs(mObj);
        handle_vccs(mObj);
        handle_tx(mObj, i, step);

        solve_lu(mObj);

        if (!useDecimation_ || keepStep_[i] != 0) {
            if (hasRelevantTraces) {
                for (const auto& j : mObj.relevantIndices) { results.xVector[j]->emplace_back(x_[j]); }
            } else {
                for (size_t j = 0; j < results.xVector.size(); ++j) {
                    if (results.xVector[j]) { results.xVector[j]->emplace_back(x_[j]); }
                }
            }
            results.timeAxis.emplace_back(step);
        }
    }
    if (!minOut_) {
        bar.complete();
        std::cout << "\n";
    }
#else
    (void) mObj;
#endif
}

void Simulation::trans_sim_gpu_monolithic_full(Matrix& mObj) {
#if defined(JOSIM_CUDA) && !defined(SLU)
    results.timeAxis.clear();
    results.timeAxis.reserve(static_cast<size_t>(numKeptSteps_));
    for (int64_t i = 0; i < simSize_; ++i) {
        if (keptSlot_[i] >= 0) { results.timeAxis.push_back(i * stepSize_); }
    }

    ProgressBar bar;
    if (!minOut_) {
        bar.create_thread();
        bar.set_bar_width(30);
        bar.fill_bar_progress_with("O");
        bar.fill_bar_remainder_with(" ");
        bar.set_status_text("Simulating (GPU RF)");
        bar.set_total(static_cast<float>(simSize_));
    }

    const int64_t       numSrc = static_cast<int64_t>(mObj.sourcegen.size());
    std::vector<double> h_srcWindow(static_cast<size_t>((windowSize_ + 2) * std::max<int64_t>(1, numSrc)), 0.0);

    for (int64_t i0 = 0; i0 < simSize_; i0 += windowSize_) {
        if (!minOut_) { bar.update(static_cast<float>(i0)); }
        const int64_t i1 = std::min<int64_t>(simSize_, i0 + windowSize_);
        const int64_t w  = i1 - i0;

        if (numSrc > 0) {
            for (int64_t s = -2; s < w; ++s) {
                const int64_t stepIdx = i0 + s;
                const double  t       = (stepIdx >= 0) ? (stepIdx * stepSize_) : 0.0;
                double*       row     = h_srcWindow.data() + (s + 2) * numSrc;
                if (stepIdx >= 0) {
                    for (int64_t srcIdx = 0; srcIdx < numSrc; ++srcIdx) {
                        row[srcIdx] = mObj.sourcegen[srcIdx].value(t);
                    }
                } else {
                    std::fill(row, row + numSrc, 0.0);
                }
            }
        }

        if (!cudaSolver_->step_monolithic_full_window(i0, i1, numSrc > 0 ? h_srcWindow.data() : nullptr)) {
            needsTR_ = true;
            if (!minOut_) {
                bar.complete();
                std::cout << "\n";
            }
            return;
        }
    }

    std::vector<double> h_traceOut;
    std::vector<double> h_xFinal;
    cudaSolver_->download_results(h_traceOut, h_xFinal);

    const int64_t N = static_cast<int64_t>(mObj.rp.size()) - 1;
    for (int64_t r = 0; r < N; ++r) { x_[r] = h_xFinal[r]; }

    int64_t traceSlot = 0;
    if (!mObj.relevantTraces.empty()) {
        for (int64_t globR : mObj.relevantIndices) {
            if (globR >= 0 && globR < N) {
                auto&         dst = *results.xVector[globR];
                const double* src = h_traceOut.data() + traceSlot * numKeptSteps_;
                dst.assign(src, src + numKeptSteps_);
                ++traceSlot;
            }
        }
    } else {
        for (int64_t globR = 0; globR < N; ++globR) {
            if (results.xVector[globR]) {
                auto&         dst = *results.xVector[globR];
                const double* src = h_traceOut.data() + traceSlot * numKeptSteps_;
                dst.assign(src, src + numKeptSteps_);
            }
            ++traceSlot;
        }
    }

    if (!minOut_) {
        bar.complete();
        std::cout << "\n";
    }
#else
    (void) mObj;
#endif
}

void Simulation::trans_sim_gpu_nodal(Matrix& mObj) {
#if defined(JOSIM_CUDA) && !defined(SLU)
    results.timeAxis.clear();
    results.timeAxis.reserve(static_cast<size_t>(numKeptSteps_));
    for (int64_t i = 0; i < simSize_; ++i) {
        if (keptSlot_[i] >= 0) { results.timeAxis.push_back(i * stepSize_); }
    }

    ProgressBar bar;
    if (!minOut_) {
        bar.create_thread();
        bar.set_bar_width(30);
        bar.fill_bar_progress_with("O");
        bar.fill_bar_remainder_with(" ");
        bar.set_status_text("Simulating (GPU Nodal)");
        bar.set_total(static_cast<float>(simSize_));
    }

    const int64_t       numSrc = static_cast<int64_t>(mObj.sourcegen.size());
    std::vector<double> h_srcWindow(static_cast<size_t>((windowSize_ + 2) * std::max<int64_t>(1, numSrc)), 0.0);

    for (int64_t i0 = 0; i0 < simSize_; i0 += windowSize_) {
        if (!minOut_) { bar.update(static_cast<float>(i0)); }
        const int64_t i1 = std::min<int64_t>(simSize_, i0 + windowSize_);
        const int64_t w  = i1 - i0;

        if (numSrc > 0) {
            for (int64_t s = -2; s < w; ++s) {
                const int64_t stepIdx = i0 + s;
                const double  t       = (stepIdx >= 0) ? (stepIdx * stepSize_) : 0.0;
                double*       row     = h_srcWindow.data() + (s + 2) * numSrc;
                if (stepIdx >= 0) {
                    for (int64_t srcIdx = 0; srcIdx < numSrc; ++srcIdx) {
                        row[srcIdx] = mObj.sourcegen[srcIdx].value(t);
                    }
                } else {
                    std::fill(row, row + numSrc, 0.0);
                }
            }
        }

        if (!cudaSolver_->step_monolithic_full_window(i0, i1, numSrc > 0 ? h_srcWindow.data() : nullptr)) {
            needsTR_ = true;
            if (!minOut_) {
                bar.complete();
                std::cout << "\n";
            }
            return;
        }
    }

    std::vector<double> h_traceOut;
    std::vector<double> h_xFinal;
    cudaSolver_->download_results(h_traceOut, h_xFinal);

    const int64_t N = static_cast<int64_t>(mObj.rp.size()) - 1;
    int64_t       traceSlot = 0;
    if (!mObj.relevantTraces.empty()) {
        for (int64_t globR : mObj.relevantIndices) {
            if (globR >= 0 && globR < N) {
                auto&         dst = *results.xVector[globR];
                const double* src = h_traceOut.data() + traceSlot * numKeptSteps_;
                dst.assign(src, src + numKeptSteps_);
                if (numKeptSteps_ > 0) { x_[globR] = dst.back(); }
                ++traceSlot;
            }
        }
    } else {
        for (int64_t globR = 0; globR < N; ++globR) {
            if (results.xVector[globR]) {
                auto&         dst = *results.xVector[globR];
                const double* src = h_traceOut.data() + traceSlot * numKeptSteps_;
                dst.assign(src, src + numKeptSteps_);
                if (numKeptSteps_ > 0) { x_[globR] = dst.back(); }
            }
            ++traceSlot;
        }
    }

    if (!minOut_) {
        bar.complete();
        std::cout << "\n";
    }
#else
    (void) mObj;
#endif
}

void Simulation::trans_sim_nodal(Matrix& mObj) {
#ifndef SLU
    results.timeAxis.clear();
    results.timeAxis.reserve(static_cast<size_t>(numKeptSteps_));
    for (int64_t i = 0; i < simSize_; ++i) {
        if (keptSlot_[i] >= 0) { results.timeAxis.push_back(i * stepSize_); }
    }
    ProgressBar bar;
    if (!minOut_) {
        bar.create_thread();
        bar.set_bar_width(30);
        bar.fill_bar_progress_with("O");
        bar.fill_bar_remainder_with(" ");
        bar.set_status_text("Simulating (Nodal)");
        bar.set_total(static_cast<float>(simSize_));
    }

    const int64_t                     N = static_cast<int64_t>(mObj.rp.size()) - 1;
    std::vector<std::vector<double>*> traceTargets;
    std::vector<int64_t>              traceGlobRows;
    traceTargets.reserve(nodalRelTraces_.size());
    traceGlobRows.reserve(nodalRelTraces_.size());
    if (!mObj.relevantTraces.empty()) {
        for (int64_t globR : mObj.relevantIndices) {
            if (globR >= 0 && globR < N) {
                traceTargets.push_back(results.xVector[globR] ? &(*results.xVector[globR]) : nullptr);
                traceGlobRows.push_back(globR);
            }
        }
    } else {
        for (int64_t globR = 0; globR < N; ++globR) {
            traceTargets.push_back(results.xVector[globR] ? &(*results.xVector[globR]) : nullptr);
            traceGlobRows.push_back(globR);
        }
    }
    std::vector<double*> tracePtrs(nodalRelTraces_.size(), nullptr);
    for (size_t tIdx = 0; tIdx < nodalRelTraces_.size(); ++tIdx) {
        const int64_t globR = traceGlobRows[tIdx];
        if (eventsOnly_ && globR >= 0 && globR < static_cast<int64_t>(useEventTracker_.size())
            && useEventTracker_[globR]) {
            continue;
        }
        if (traceTargets[tIdx]) {
            traceTargets[tIdx]->resize(static_cast<size_t>(numKeptSteps_), 0.0);
            tracePtrs[tIdx] = traceTargets[tIdx]->data();
        }
    }

    b_.assign(std::max<size_t>(mObj.rp.size(), x_.size()), 0.0);
    auto read_nx = [&](int32_t idx) -> double {
        if (idx >= 0) { return nodalX_[idx]; }
        if (idx <= -2) { return nodalX_[-idx - 2]; }
        return 0.0;
    };

    const int64_t nJJ  = static_cast<int64_t>(nodalJJs_.size());
    const int64_t nRes = static_cast<int64_t>(nodalRess_.size());
    const int64_t nInd = static_cast<int64_t>(nodalInds_.size());
    const int64_t nCap = static_cast<int64_t>(nodalCaps_.size());
    const int64_t nCS  = static_cast<int64_t>(nodalCSs_.size());
    const int64_t nVS  = static_cast<int64_t>(nodalVSs_.size());
    const int64_t nPS  = static_cast<int64_t>(nodalPSs_.size());
    const int64_t nCC  = static_cast<int64_t>(nodalCCVSs_.size());
    const int64_t nVC  = static_cast<int64_t>(nodalVCCSs_.size());
    const int64_t nTH  = static_cast<int64_t>(nodalTxHalves_.size());

    const bool canRollback = (!fixedStep_ && rollbackMode_ > 0 && !hasJJThermalNoise_ && !hasResistorThermalNoise_
                              && !saveStateFile_.has_value() && !loadStateFile_.has_value());
    int        ckptSlot        = 0;
    int64_t    subStepEndIdx   = -1;
    int64_t    localRollbacks  = 0;
    int64_t    minSubSteps     = 1;
    int64_t    lastWinExitStep = -1;
    int64_t    lastWinSubSteps = 1;
    subSteps_                  = 1;
    subStepIdx_                = 0;
    baseStepSize_              = stepSize_;
    ckpt_[0].valid             = false;
    ckpt_[1].valid             = false;

    for (int64_t i = 0; i < simSize_; ++i) {
        if (subSteps_ > minSubSteps && i >= subStepEndIdx) {
            lastWinExitStep   = i;
            lastWinSubSteps   = subSteps_;
            const double minH = baseStepSize_ / static_cast<double>(minSubSteps);
            rescale_nodal_timestep(stepSize_, minH, i > 0);
            subSteps_ = minSubSteps;
            if (canRollback) {
                if (!(ckpt_[0].valid && ckpt_[0].stepIdx == i) && !(ckpt_[1].valid && ckpt_[1].stepIdx == i)) {
                    save_nodal_checkpoint(ckpt_[ckptSlot], i);
                    ckptSlot ^= 1;
                }
            }
        } else if (canRollback && (i & 127) == 0) {
            if (!(ckpt_[0].valid && ckpt_[0].stepIdx == i) && !(ckpt_[1].valid && ckpt_[1].stepIdx == i)) {
                save_nodal_checkpoint(ckpt_[ckptSlot], i);
                ckptSlot ^= 1;
            }
        }

        const bool checkPhase       = (static_cast<double>(i) / static_cast<double>(simSize_) > 0.01);
        if (!minOut_) { bar.update(static_cast<float>(i)); }
        const int  subStart         = (i == 0) ? (subSteps_ - 1) : 0;
        bool       stepNeedsTR      = false;
        double     maxBasePhaseJump = 0.0;

        for (int sub = subStart; sub < subSteps_; ++sub) {
            subStepIdx_         = sub;
            const double sTilde = (i > 0)
                                          ? (static_cast<double>(i - 1)
                                             + static_cast<double>(sub + 1) / static_cast<double>(subSteps_))
                                          : 0.0;
            const double step   = sTilde * baseStepSize_;

            std::fill(nodalB_.begin(), nodalB_.end(), 0.0);
            bool stepNeedsRLU = false;

#ifdef _OPENMP
            if (parallel_ && nJJ >= 16384) {
                const int nThreads = std::min<int>(8, omp_get_max_threads());
#pragma omp parallel for schedule(static) num_threads(nThreads) reduction(|| : stepNeedsTR, stepNeedsRLU) \
        reduction(max : maxBasePhaseJump)
                for (int64_t jIdx = 0; jIdx < nJJ; ++jIdx) {
                    if (stepNeedsTR) { continue; }
                    GpuJJ& gj  = nodalJJs_[jIdx];
                    JJ&    jj  = jjs_[jIdx];
                    double pn1 = read_nx(gj.posIdx) - read_nx(gj.negIdx);
                    double vn1 = gj.vn1;
                    if (i > 0) {
                        if (atyp_ == AnalysisType::Voltage) {
                            vn1 = pn1;
                            pn1 = gj.gVar * (pn1 - b_[gj.varIdx]);
                        } else {
                            vn1 = gj.gVar * (pn1 - b_[gj.varIdx]);
                        }
                    }
                    gj.pn1             = pn1;
                    gj.vn1             = vn1;
                    const double v0    = (5.0 / 2.0) * vn1 - 2.0 * gj.vn2 + (1.0 / 2.0) * gj.vn3;
                    const double phi0  = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gj.pn2
                                         + ((1.0 / Constants::SIGMA) * ((2.0 * stepSize_) / 3.0)) * v0;
                    gj.phi0            = phi0;
                    const double dPhi  = std::abs(phi0 - pn1);
                    const double dBase = dPhi * static_cast<double>(subSteps_);
                    if (dBase > maxBasePhaseJump) { maxBasePhaseJump = dBase; }
                    if (checkPhase && dPhi > (0.20 * 2.0 * Constants::PI)) {
                        stepNeedsTR = true;
                        continue;
                    }
                    double bVar = 0.0;
                    if (atyp_ == AnalysisType::Voltage) {
                        bVar = Constants::SIGMA
                               * (-(2.0 / stepSize_) * pn1 + (1.0 / (2.0 * stepSize_)) * gj.pn2);
                    } else {
                        bVar = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gj.pn2;
                    }
                    b_[gj.varIdx] = bVar;
                    gj.pn4        = gj.pn3;
                    gj.pn3        = gj.pn2;
                    gj.pn2        = pn1;
                    gj.vn6        = gj.vn5;
                    gj.vn5        = gj.vn4;
                    gj.vn4        = gj.vn3;
                    gj.vn3        = gj.vn2;
                    if (gj.rtype == 1 && jj.update_value(v0)) {
                        const double newNz  = jj.matrixInfo.nonZeros_.back();
                        const double oldG   = -gj.gScale / gj.curNzVal;
                        const double newG   = -gj.gScale / newNz;
                        const double deltaG = newG - oldG;
                        gj.curNzVal         = newNz;
                        if (gj.nzIdxPP >= 0) {
#pragma omp atomic
                            nodalNz_[gj.nzIdxPP] += deltaG;
                        }
                        if (gj.nzIdxQQ >= 0) {
#pragma omp atomic
                            nodalNz_[gj.nzIdxQQ] += deltaG;
                        }
                        if (gj.nzIdxPQ >= 0) {
#pragma omp atomic
                            nodalNz_[gj.nzIdxPQ] -= deltaG;
                        }
                        if (gj.nzIdxQP >= 0) {
#pragma omp atomic
                            nodalNz_[gj.nzIdxQP] -= deltaG;
                        }
                        stepNeedsRLU = true;
                    }
                    // update_value also sets the transition branch's offset current it_ (its sign follows v0), which
                    // can change while the conductance does not; the current RHS below reads gj.it, so copy it here.
                    if (gj.rtype == 1) { gj.it = jj.it_; }
                    double ic_sin_phi = 0.0;
                    if (gj.cprLen == 1) {
                        ic_sin_phi = gj.ic * (gj.cpr[0] * std::sin(phi0 - gj.phiOff));
                    } else {
                        for (int harm = 0; harm < gj.cprLen; ++harm) {
                            ic_sin_phi += gj.ic * (gj.cpr[harm] * std::sin((harm + 1) * (phi0 - gj.phiOff)));
                        }
                    }
                    double bCur = 0.0;
                    if (gj.tDep != 0) {
                        ic_sin_phi = JJ::tdep_supercurrent(gj.cpr, gj.cprLen, phi0, gj.phiOff, gj.d, gj.t, gj.del, gj.rn);
                    }
                    bCur = gj.curNzVal
                           * (ic_sin_phi - (((2.0 * gj.c) / stepSize_) * vn1)
                              + ((gj.c / (2.0 * stepSize_)) * gj.vn2) + gj.it);
                    b_[gj.curIdx]     = bCur;
                    gj.vn2            = vn1;
                    const double gCur = -1.0 / gj.curNzVal;
                    const double gJ   = gj.gScale * gCur;
                    const double jJJ  = (atyp_ == AnalysisType::Voltage) ? (gCur * bCur) : (gCur * bCur + gJ * bVar);
                    if (gj.posIdx >= 0) {
#pragma omp atomic
                        nodalB_[gj.posIdx] += jJJ;
                    }
                    if (gj.negIdx >= 0) {
#pragma omp atomic
                        nodalB_[gj.negIdx] -= jJJ;
                    }
                }
            } else
#endif
            {
                for (int64_t jIdx = 0; jIdx < nJJ; ++jIdx) {
                    GpuJJ& gj  = nodalJJs_[jIdx];
                    JJ&    jj  = jjs_[jIdx];
                    double pn1 = read_nx(gj.posIdx) - read_nx(gj.negIdx);
                    double vn1 = gj.vn1;
                    if (i > 0) {
                        if (atyp_ == AnalysisType::Voltage) {
                            vn1 = pn1;
                            pn1 = gj.gVar * (pn1 - b_[gj.varIdx]);
                        } else {
                            vn1 = gj.gVar * (pn1 - b_[gj.varIdx]);
                        }
                    }
                    gj.pn1             = pn1;
                    gj.vn1             = vn1;
                    const double v0    = (5.0 / 2.0) * vn1 - 2.0 * gj.vn2 + (1.0 / 2.0) * gj.vn3;
                    const double phi0  = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gj.pn2
                                         + ((1.0 / Constants::SIGMA) * ((2.0 * stepSize_) / 3.0)) * v0;
                    gj.phi0            = phi0;
                    const double dPhi  = std::abs(phi0 - pn1);
                    const double dBase = dPhi * static_cast<double>(subSteps_);
                    if (dBase > maxBasePhaseJump) { maxBasePhaseJump = dBase; }
                    if (checkPhase && dPhi > (0.20 * 2.0 * Constants::PI)) {
                        offendingJJ_ = jj.netlistInfo.label_;
                        stepNeedsTR  = true;
                        break;
                    }
                    double bVar = 0.0;
                    if (atyp_ == AnalysisType::Voltage) {
                        bVar = Constants::SIGMA
                               * (-(2.0 / stepSize_) * pn1 + (1.0 / (2.0 * stepSize_)) * gj.pn2);
                    } else {
                        bVar = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gj.pn2;
                    }
                    b_[gj.varIdx] = bVar;
                    gj.pn4        = gj.pn3;
                    gj.pn3        = gj.pn2;
                    gj.pn2        = pn1;
                    gj.vn6        = gj.vn5;
                    gj.vn5        = gj.vn4;
                    gj.vn4        = gj.vn3;
                    gj.vn3        = gj.vn2;
                    if (gj.rtype == 1 && jj.update_value(v0)) {
                        const double newNz  = jj.matrixInfo.nonZeros_.back();
                        const double oldG   = -gj.gScale / gj.curNzVal;
                        const double newG   = -gj.gScale / newNz;
                        const double deltaG = newG - oldG;
                        gj.curNzVal         = newNz;
                        if (gj.nzIdxPP >= 0) { nodalNz_[gj.nzIdxPP] += deltaG; }
                        if (gj.nzIdxQQ >= 0) { nodalNz_[gj.nzIdxQQ] += deltaG; }
                        if (gj.nzIdxPQ >= 0) { nodalNz_[gj.nzIdxPQ] -= deltaG; }
                        if (gj.nzIdxQP >= 0) { nodalNz_[gj.nzIdxQP] -= deltaG; }
                        stepNeedsRLU = true;
                    }
                    // update_value also sets the transition branch's offset current it_ (its sign follows v0), which
                    // can change while the conductance does not; the current RHS below reads gj.it, so copy it here.
                    if (gj.rtype == 1) { gj.it = jj.it_; }
                    double ic_sin_phi = 0.0;
                    if (gj.cprLen == 1) {
                        ic_sin_phi = gj.ic * (gj.cpr[0] * std::sin(phi0 - gj.phiOff));
                    } else {
                        for (int harm = 0; harm < gj.cprLen; ++harm) {
                            ic_sin_phi += gj.ic * (gj.cpr[harm] * std::sin((harm + 1) * (phi0 - gj.phiOff)));
                        }
                    }
                    double bCur = 0.0;
                    if (gj.tDep != 0) {
                        ic_sin_phi = JJ::tdep_supercurrent(gj.cpr, gj.cprLen, phi0, gj.phiOff, gj.d, gj.t, gj.del, gj.rn);
                    }
                    bCur = gj.curNzVal
                           * (ic_sin_phi - (((2.0 * gj.c) / stepSize_) * vn1)
                              + ((gj.c / (2.0 * stepSize_)) * gj.vn2) + gj.it);
                    b_[gj.curIdx]     = bCur;
                    gj.vn2            = vn1;
                    const double gCur = -1.0 / gj.curNzVal;
                    const double gJ   = gj.gScale * gCur;
                    const double jJJ  = (atyp_ == AnalysisType::Voltage) ? (gCur * bCur) : (gCur * bCur + gJ * bVar);
                    if (gj.posIdx >= 0) { nodalB_[gj.posIdx] += jJJ; }
                    if (gj.negIdx >= 0) { nodalB_[gj.negIdx] -= jJJ; }
                }
            }

            if (stepNeedsTR) { break; }
            if (stepNeedsRLU) {
                int64_t ok = klu_l_refactor(
                        nodalRp_.data(), nodalCi_.data(), nodalNz_.data(), SymbolicRed_, NumericRed_, &CommonRed_);
                if (!ok) {
                    klu_l_free_numeric(&NumericRed_, &CommonRed_);
                    NumericRed_ = klu_l_factor(
                            nodalRp_.data(), nodalCi_.data(), nodalNz_.data(), SymbolicRed_, &CommonRed_);
                }
            }

            // Resistors (Phase mode)
            if (atyp_ == AnalysisType::Phase) {
                for (int64_t rIdx = 0; rIdx < nRes; ++rIdx) {
                    GpuRes&      gr    = nodalRess_[rIdx];
                    const double vDiff = read_nx(gr.posIdx) - read_nx(gr.negIdx);
                    const double pn1   = gr.alpha * vDiff + (1.0 - gr.alpha) * gr.pn1;
                    const double bRes  = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gr.pn2;
                    b_[gr.curIdx]      = bRes;
                    gr.pn2             = pn1;
                    gr.pn1             = bRes;
                    const double jRes  = gr.g * bRes;
                    if (gr.posIdx >= 0) { nodalB_[gr.posIdx] += jRes; }
                    if (gr.negIdx >= 0) { nodalB_[gr.negIdx] -= jRes; }
                }
            }

            // Inductors (Voltage mode)
            if (atyp_ == AnalysisType::Voltage) {
                const double h = stepSize_;
                for (int64_t lIdx = 0; lIdx < nInd; ++lIdx) {
                    GpuInd&      gi    = nodalInds_[lIdx];
                    const double iPrev = (gi.g > 0.0) ? x_[gi.curIdx] : nodalX_[gi.curIdx];
                    double       bVal  = -(2.0 * gi.L / h) * iPrev + (gi.L / (2.0 * h)) * gi.In2;
                    if (gi.g > 0.0) {
                        b_[gi.curIdx]     = bVal;
                        const double jInd = gi.g * bVal;
                        if (gi.posIdx >= 0) { nodalB_[gi.posIdx] += jInd; }
                        if (gi.negIdx >= 0) { nodalB_[gi.negIdx] -= jInd; }
                    } else {
                        for (int32_t m = gi.mutStart; m < gi.mutStart + gi.mutCount; ++m) {
                            const GpuMut& gm    = nodalMuts_[m];
                            const GpuInd& other = nodalInds_[gm.targetIndIdx];
                            const double  oPrev = (other.g > 0.0) ? x_[other.curIdx] : nodalX_[other.curIdx];
                            bVal               += -(2.0 * gm.M / h) * oPrev + (gm.M / (2.0 * h)) * other.In2;
                        }
                        nodalB_[gi.curIdx] = bVal;
                    }
                }
                for (int64_t lIdx = 0; lIdx < nInd; ++lIdx) {
                    GpuInd& gi = nodalInds_[lIdx];
                    gi.In4     = gi.In3;
                    gi.In3     = gi.In2;
                    gi.In2     = (gi.g > 0.0) ? x_[gi.curIdx] : nodalX_[gi.curIdx];
                }
            }

            // Capacitors
            for (int64_t cIdx = 0; cIdx < nCap; ++cIdx) {
                GpuCap&      gc   = nodalCaps_[cIdx];
                const double pn1  = read_nx(gc.posIdx) - read_nx(gc.negIdx);
                double       bCap = 0.0;
                if (atyp_ == AnalysisType::Voltage) {
                    bCap = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gc.pn2;
                } else {
                    bCap   = (8.0 / 3.0) * pn1 - (22.0 / 9.0) * gc.pn2 + (8.0 / 9.0) * gc.pn3 - (1.0 / 9.0) * gc.pn4;
                    gc.pn4 = gc.pn3;
                    gc.pn3 = gc.pn2;
                }
                gc.pn2            = pn1;
                gc.pn1            = pn1;
                b_[gc.curIdx]     = bCap;
                const double jCap = gc.g * bCap;
                if (gc.posIdx >= 0) { nodalB_[gc.posIdx] += jCap; }
                if (gc.negIdx >= 0) { nodalB_[gc.negIdx] -= jCap; }
            }

            // Current Sources
            for (int64_t cIdx = 0; cIdx < nCS; ++cIdx) {
                const GpuCS& cs     = nodalCSs_[cIdx];
                const double srcVal = mObj.sourcegen[cs.srcIdx].value(step);
                if (cs.posIdx >= 0) { nodalB_[cs.posIdx] -= srcVal; }
                if (cs.negIdx >= 0) { nodalB_[cs.negIdx] += srcVal; }
            }

            // Voltage Sources
            for (int64_t vIdx = 0; vIdx < nVS; ++vIdx) {
                GpuVS&       vs     = nodalVSs_[vIdx];
                const double srcVal = mObj.sourcegen[vs.srcIdx].value(step);
                if (atyp_ == AnalysisType::Voltage) {
                    nodalB_[vs.curIdx] = srcVal;
                } else {
                    const double pn1   = read_nx(vs.posIdx) - read_nx(vs.negIdx);
                    nodalB_[vs.curIdx] = ((2.0 * stepSize_) / (3.0 * Constants::SIGMA)) * srcVal
                                         + (4.0 / 3.0) * pn1 - (1.0 / 3.0) * vs.pn2;
                    vs.pn2 = pn1;
                    vs.pn1 = pn1;
                }
            }

            // Phase Sources
            for (int64_t pIdx = 0; pIdx < nPS; ++pIdx) {
                const GpuPS& ps = nodalPSs_[pIdx];
                const double s0 = mObj.sourcegen[ps.srcIdx].value(step);
                if (atyp_ == AnalysisType::Phase) {
                    nodalB_[ps.curIdx] = s0;
                } else {
                    if (i == 0) {
                        nodalB_[ps.curIdx] = (Constants::SIGMA / stepSize_) * ((3.0 / 2.0) * s0);
                    } else {
                        const double t1    = step - stepSize_;
                        const double t2    = step - 2.0 * stepSize_;
                        const double s1    = (t1 >= -1e-18) ? mObj.sourcegen[ps.srcIdx].value(std::max(0.0, t1)) : 0.0;
                        const double s2    = (t2 >= -1e-18) ? mObj.sourcegen[ps.srcIdx].value(std::max(0.0, t2)) : 0.0;
                        nodalB_[ps.curIdx] = (Constants::SIGMA / stepSize_) * ((3.0 / 2.0) * s0 - 2.0 * s1 + 0.5 * s2);
                    }
                }
            }

            // CCVS & VCCS (Phase mode)
            if (atyp_ == AnalysisType::Phase) {
                for (int64_t idx = 0; idx < nCC; ++idx) {
                    GpuCCVS&     cc    = nodalCCVSs_[idx];
                    const double pn1   = read_nx(cc.posIdx) - read_nx(cc.negIdx);
                    nodalB_[cc.curIdx] = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * cc.pn2;
                    cc.pn2             = pn1;
                    cc.pn1             = pn1;
                }
                for (int64_t idx = 0; idx < nVC; ++idx) {
                    GpuVCCS&     vc    = nodalVCCSs_[idx];
                    const double pn1   = read_nx(vc.posIdx2) - read_nx(vc.negIdx2);
                    nodalB_[vc.curIdx] = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * vc.pn2;
                    vc.pn2             = pn1;
                    vc.pn1             = pn1;
                }
            }

            // Transmission Lines
            for (int64_t thIdx = 0; thIdx < nTH; ++thIdx) {
                const GpuTxHalf& th      = nodalTxHalves_[thIdx];
                const auto&      tx      = txlines_[th.txIdx];
                const double     Z       = tx.netlistInfo.value_;
                const int64_t    k       = tx.timestepDelay_;
                const int64_t    hSize   = tx.histSize_;
                const double     cZPhi   = (Z / Constants::SIGMA) * ((2.0 * stepSize_) / 3.0);
                const auto&      hist    = tx.hist_;
                const double     alpha   = tx.fracDelay_;
                const double     oma     = 1.0 - alpha;
                const int64_t    effStep = tx.loadedSteps_ + i;
                double           rem     = 0.0;
                if (subSteps_ > 1) {
                    const double uDel  = static_cast<double>(tx.loadedSteps_) + sTilde - (static_cast<double>(k) + alpha);
                    const double stepU = 1.0 / static_cast<double>(subSteps_);
                    auto         eval_hist = [&](double u, int field) -> double {
                        if (u < 0.0) { return 0.0; }
                        const int64_t maxSlot = std::max<int64_t>(0, effStep - 1);
                        const int64_t mc      = std::min<int64_t>(maxSlot, static_cast<int64_t>(std::ceil(u - 1e-12)));
                        const double  ac      = std::max(0.0, std::min(1.0, static_cast<double>(mc) - u));
                        const auto&   e0      = hist[mc % hSize];
                        const double  s0      = (field == 0) ? e0.v1 : ((field == 1) ? e0.v2 : ((field == 2) ? e0.i1 : e0.i2));
                        double        s1      = 0.0;
                        if (mc >= 1) {
                            const auto& e1 = hist[(mc - 1) % hSize];
                            s1             = (field == 0) ? e1.v1 : ((field == 1) ? e1.v2 : ((field == 2) ? e1.i1 : e1.i2));
                        }
                        return (1.0 - ac) * s0 + ac * s1;
                    };
                    if (uDel >= 0.0) {
                        if (th.isPort2 == 0) {
                            const double nk_2 = eval_hist(uDel, 1);
                            const double I2nk = eval_hist(uDel, 3);
                            if (atyp_ == AnalysisType::Voltage) {
                                rem = Z * I2nk + nk_2;
                            } else {
                                rem = cZPhi * I2nk + nk_2 - (4.0 / 3.0) * eval_hist(uDel - stepU, 1)
                                      + (1.0 / 3.0) * eval_hist(uDel - 2.0 * stepU, 1);
                            }
                        } else {
                            const double nk_1 = eval_hist(uDel, 0);
                            const double I1nk = eval_hist(uDel, 2);
                            if (atyp_ == AnalysisType::Voltage) {
                                rem = Z * I1nk + nk_1;
                            } else {
                                rem = cZPhi * I1nk + nk_1 - (4.0 / 3.0) * eval_hist(uDel - stepU, 0)
                                      + (1.0 / 3.0) * eval_hist(uDel - 2.0 * stepU, 0);
                            }
                        }
                    }
                } else if (effStep >= k) {
                    const int64_t m = effStep - k;
                    if (alpha > 0.0) {
                        auto interp_v1 = [&](int64_t idx) -> double {
                            if (idx < 0) { return 0.0; }
                            const double s0 = hist[idx % hSize].v1;
                            const double s1 = (idx >= 1) ? hist[(idx - 1) % hSize].v1 : 0.0;
                            return oma * s0 + alpha * s1;
                        };
                        auto interp_v2 = [&](int64_t idx) -> double {
                            if (idx < 0) { return 0.0; }
                            const double s0 = hist[idx % hSize].v2;
                            const double s1 = (idx >= 1) ? hist[(idx - 1) % hSize].v2 : 0.0;
                            return oma * s0 + alpha * s1;
                        };
                        auto interp_i1 = [&](int64_t idx) -> double {
                            if (idx < 0) { return 0.0; }
                            const double s0 = hist[idx % hSize].i1;
                            const double s1 = (idx >= 1) ? hist[(idx - 1) % hSize].i1 : 0.0;
                            return oma * s0 + alpha * s1;
                        };
                        auto interp_i2 = [&](int64_t idx) -> double {
                            if (idx < 0) { return 0.0; }
                            const double s0 = hist[idx % hSize].i2;
                            const double s1 = (idx >= 1) ? hist[(idx - 1) % hSize].i2 : 0.0;
                            return oma * s0 + alpha * s1;
                        };
                        if (th.isPort2 == 0) {
                            const double nk_2 = interp_v2(m);
                            const double I2nk = interp_i2(m);
                            if (atyp_ == AnalysisType::Voltage) {
                                rem = Z * I2nk + nk_2;
                            } else {
                                rem = cZPhi * I2nk + nk_2 - (4.0 / 3.0) * interp_v2(m - 1)
                                      + (1.0 / 3.0) * interp_v2(m - 2);
                            }
                        } else {
                            const double nk_1 = interp_v1(m);
                            const double I1nk = interp_i1(m);
                            if (atyp_ == AnalysisType::Voltage) {
                                rem = Z * I1nk + nk_1;
                            } else {
                                rem = cZPhi * I1nk + nk_1 - (4.0 / 3.0) * interp_v1(m - 1)
                                      + (1.0 / 3.0) * interp_v1(m - 2);
                            }
                        }
                    } else {
                        const auto& h_k = hist[m % hSize];
                        if (th.isPort2 == 0) {
                            if (atyp_ == AnalysisType::Voltage) {
                                rem = Z * h_k.i2 + h_k.v2;
                            } else if (effStep == k) {
                                rem = cZPhi * h_k.i2 + h_k.v2;
                            } else if (effStep == k + 1) {
                                rem = cZPhi * h_k.i2 + h_k.v2 - (4.0 / 3.0) * hist[(m - 1) % hSize].v2;
                            } else {
                                rem = cZPhi * h_k.i2 + h_k.v2 - (4.0 / 3.0) * hist[(m - 1) % hSize].v2
                                      + (1.0 / 3.0) * hist[(m - 2) % hSize].v2;
                            }
                        } else {
                            if (atyp_ == AnalysisType::Voltage) {
                                rem = Z * h_k.i1 + h_k.v1;
                            } else if (effStep == k) {
                                rem = cZPhi * h_k.i1 + h_k.v1;
                            } else if (effStep == k + 1) {
                                rem = cZPhi * h_k.i1 + h_k.v1 - (4.0 / 3.0) * hist[(m - 1) % hSize].v1;
                            } else {
                                rem = cZPhi * h_k.i1 + h_k.v1 - (4.0 / 3.0) * hist[(m - 1) % hSize].v1
                                      + (1.0 / 3.0) * hist[(m - 2) % hSize].v1;
                            }
                        }
                    }
                }
                double bTx = rem * tx.atten_;
                if (atyp_ == AnalysisType::Phase) { bTx += (4.0 / 3.0) * th.n1 - (1.0 / 3.0) * th.n2; }
                b_[th.curIdx]    = bTx;
                const double jTx = th.g * bTx;
                if (th.posIdx >= 0) { nodalB_[th.posIdx] += jTx; }
                if (th.negIdx >= 0) { nodalB_[th.negIdx] -= jTx; }
            }

            // Solve reduced system A_red * x_red = b_red
            std::copy(nodalB_.begin(), nodalB_.end(), nodalX_.begin());
            simOK_ = klu_l_tsolve(SymbolicRed_, NumericRed_, nodalNRed_, 1, nodalX_.data(), &CommonRed_);
            if (!simOK_) { Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR); }

            // Reconstruct eliminated uncoupled inductor currents in Voltage mode
            if (atyp_ == AnalysisType::Voltage) {
                for (int64_t lIdx = 0; lIdx < nInd; ++lIdx) {
                    const GpuInd& gi = nodalInds_[lIdx];
                    if (gi.g > 0.0) {
                        const double vDiff = read_nx(gi.posIdx) - read_nx(gi.negIdx);
                        x_[gi.curIdx]      = gi.g * (vDiff - b_[gi.curIdx]);
                    }
                }
            }

            // Record transmission line history and update port state
            for (int64_t thIdx = 0; thIdx < nTH; ++thIdx) {
                GpuTxHalf&   th    = nodalTxHalves_[thIdx];
                auto&        tx    = txlines_[th.txIdx];
                const double vPort = read_nx(th.posIdx) - read_nx(th.negIdx);
                const double iPort = th.g * (vPort - b_[th.curIdx]);
                if (sub == subSteps_ - 1) {
                    const int64_t slot = (tx.loadedSteps_ + i) % tx.histSize_;
                    if (th.isPort2 == 0) {
                        tx.hist_[slot].v1 = vPort;
                        tx.hist_[slot].i1 = iPort;
                    } else {
                        tx.hist_[slot].v2 = vPort;
                        tx.hist_[slot].i2 = iPort;
                    }
                }
                if (atyp_ == AnalysisType::Phase) {
                    th.n2 = th.n1;
                    th.n1 = vPort;
                }
            }
        }

        if (stepNeedsTR) {
            if (canRollback && subSteps_ < 16) {
                int     rbSlot   = -1;
                int64_t bestStep = -1;
                for (int s = 0; s < 2; ++s) {
                    if (ckpt_[s].valid && ckpt_[s].stepIdx <= i
                        && (i - ckpt_[s].stepIdx >= 32 || ckpt_[s].stepIdx == 0)) {
                        if (ckpt_[s].stepIdx > bestStep) {
                            bestStep = ckpt_[s].stepIdx;
                            rbSlot   = s;
                        }
                    }
                }
                if (rbSlot < 0) {
                    for (int s = 0; s < 2; ++s) {
                        if (ckpt_[s].valid && ckpt_[s].stepIdx <= i && ckpt_[s].stepIdx > bestStep) {
                            bestStep = ckpt_[s].stepIdx;
                            rbSlot   = s;
                        }
                    }
                }
                if (rbSlot >= 0 && ckpt_[rbSlot].valid) {
                    const int64_t failingSubSteps = subSteps_;
                    const double  oldH            = stepSize_;
                    const bool    winExitReTrig   = (failingSubSteps == minSubSteps && lastWinExitStep >= 0
                                                     && (i - lastWinExitStep) <= 64);
                    if (winExitReTrig) {
                        minSubSteps = std::max(minSubSteps * 2, lastWinSubSteps);
                    }
                    const int64_t newSubSteps
                            = winExitReTrig ? minSubSteps : std::max(ckpt_[rbSlot].subSteps * 2, failingSubSteps * 2);
                    const double  newH = baseStepSize_ / static_cast<double>(newSubSteps);
                    ++localRollbacks;
                    ++stepHalvings_;
                    if (verb_ >= 1 || warnStep_) {
                        std::cout << "JoSIM: Local rollback #" << localRollbacks << " at step " << i << " -> "
                                  << ckpt_[rbSlot].stepIdx << " triggered by "
                                  << (offendingJJ_.empty() ? "JJ" : offendingJJ_) << " (sub-steps " << failingSubSteps
                                  << " -> " << newSubSteps << ", h = " << oldH << " -> " << newH << ")\n";
                    }
                    restore_nodal_checkpoint(ckpt_[rbSlot]);
                    subSteps_     = newSubSteps;
                    subStepEndIdx = (rollbackMode_ >= 2 || localRollbacks > 8)
                                            ? simSize_
                                            : std::max(subStepEndIdx, std::min(simSize_, i + 128));
                    rescale_nodal_timestep(ckpt_[rbSlot].stepSize, newH, ckpt_[rbSlot].stepIdx > 0);
                    i = ckpt_[rbSlot].stepIdx - 1;
                    continue;
                }
            }
            stepSize_ = baseStepSize_;
            subSteps_ = 1;
            needsTR_  = true;
            if (!minOut_) {
                bar.complete();
                std::cout << "\n";
            }
            return;
        }

        if (subSteps_ > 1 && subStepEndIdx < simSize_ && maxBasePhaseJump > (0.125 * 2.0 * Constants::PI)) {
            subStepEndIdx = std::max(subStepEndIdx, std::min(simSize_, i + 64));
        }

        // Store kept outputs
        const int32_t kSlot = keptSlot_[i];
        if (kSlot >= 0) {
            for (size_t tIdx = 0; tIdx < nodalRelTraces_.size(); ++tIdx) {
                double*       dst      = tracePtrs[tIdx];
                const int64_t globR    = traceGlobRows[tIdx];
                const bool    trackEvt = eventsOnly_ && globR >= 0
                                      && globR < static_cast<int64_t>(useEventTracker_.size())
                                      && useEventTracker_[globR];
                if (!dst && !trackEvt) { continue; }
                const GpuRelTrace& tr  = nodalRelTraces_[tIdx];
                double             val = 0.0;
                if (tr.traceType == 0) {
                    val = (tr.localAbsIdx >= 0 && tr.localAbsIdx < nodalNRed_) ? nodalX_[tr.localAbsIdx] : 0.0;
                } else {
                    const double vDiff = read_nx(tr.posIdx) - read_nx(tr.negIdx);
                    if (tr.traceType == 1) {
                        const GpuJJ& jj = nodalJJs_[tr.jjIdx];
                        val             = jj.gVar * (vDiff - b_[jj.varIdx]);
                    } else if (tr.traceType == 2) {
                        const GpuJJ& jj   = nodalJJs_[tr.jjIdx];
                        const double gCur = -1.0 / jj.curNzVal;
                        const double gJ   = jj.gScale * gCur;
                        const double jJJ  = (atyp_ == AnalysisType::Voltage)
                                                    ? (gCur * b_[jj.curIdx])
                                                    : (gCur * b_[jj.curIdx] + gJ * b_[jj.varIdx]);
                        val               = gJ * vDiff - jJJ;
                    } else if (tr.traceType == 3) {
                        val = tr.gBranch * (vDiff - b_[tr.localAbsIdx]);
                    } else if (tr.traceType == 4) {
                        val = vDiff;
                    }
                }
                if (trackEvt) {
                    record_inloop_event(globR, kSlot, val);
                } else {
                    dst[kSlot] = val;
                }
            }
        }
    }

    stepSize_   = baseStepSize_;
    subSteps_   = 1;
    subStepIdx_ = 0;

    if (!minOut_) {
        bar.complete();
        std::cout << "\n";
    }
#else
    (void) mObj;
#endif
}

void Simulation::trans_sim_nodal_omp_windowed(Matrix& mObj) {
#ifndef SLU
    results.timeAxis.clear();
    results.timeAxis.reserve(static_cast<size_t>(numKeptSteps_));
    for (int64_t i = 0; i < simSize_; ++i) {
        if (keptSlot_[i] >= 0) { results.timeAxis.push_back(i * stepSize_); }
    }

    ProgressBar bar;
    if (!minOut_) {
        bar.create_thread();
        bar.set_bar_width(30);
        bar.fill_bar_progress_with("O");
        bar.fill_bar_remainder_with(" ");
        bar.set_status_text("Simulating (Nodal PTL)");
        bar.set_total(static_cast<float>(simSize_));
    }

    b_.assign(std::max<size_t>(mObj.rp.size(), x_.size()), 0.0);

    const int64_t       nParts = static_cast<int64_t>(nodalPartitions_.size());
    const int64_t       numSrc = static_cast<int64_t>(mObj.sourcegen.size());
    std::vector<double> srcWin(static_cast<size_t>((windowSize_ + 2) * std::max<int64_t>(1, numSrc)), 0.0);
    std::vector<double> dirichletB(static_cast<size_t>(std::max<int32_t>(1, nodalNRed_) * windowSize_), 0.0);

    auto eval_tx_rem = [&](const TransmissionLine& tx, int64_t effStep, bool isPort2) -> double {
        const int64_t k = tx.timestepDelay_;
        if (effStep < k) { return 0.0; }
        const double  Z     = tx.netlistInfo.value_;
        const int64_t hSize = tx.histSize_;
        const double  cZPhi = (Z / Constants::SIGMA) * ((2.0 * stepSize_) / 3.0);
        const auto&   hist  = tx.hist_;
        const double  alpha = tx.fracDelay_;
        const double  oma   = 1.0 - alpha;
        const int64_t m     = effStep - k;
        if (alpha > 0.0) {
            auto interp_rem_v = [&](int64_t idx) -> double {
                if (idx < 0) { return 0.0; }
                const auto&  h0 = hist[idx % hSize];
                const double s0 = isPort2 ? h0.v1 : h0.v2;
                if (idx < 1) { return oma * s0; }
                const auto&  h1 = hist[(idx - 1) % hSize];
                const double s1 = isPort2 ? h1.v1 : h1.v2;
                return oma * s0 + alpha * s1;
            };
            auto interp_rem_i = [&](int64_t idx) -> double {
                if (idx < 0) { return 0.0; }
                const auto&  h0 = hist[idx % hSize];
                const double s0 = isPort2 ? h0.i1 : h0.i2;
                if (idx < 1) { return oma * s0; }
                const auto&  h1 = hist[(idx - 1) % hSize];
                const double s1 = isPort2 ? h1.i1 : h1.i2;
                return oma * s0 + alpha * s1;
            };
            const double v_nk = interp_rem_v(m);
            const double i_nk = interp_rem_i(m);
            if (atyp_ == AnalysisType::Voltage) { return tx.atten_ * (Z * i_nk + v_nk); }
            return tx.atten_
                   * (cZPhi * i_nk + v_nk - (4.0 / 3.0) * interp_rem_v(m - 1) + (1.0 / 3.0) * interp_rem_v(m - 2));
        }
        const auto&  h_k = hist[m % hSize];
        const double v_k = isPort2 ? h_k.v1 : h_k.v2;
        const double i_k = isPort2 ? h_k.i1 : h_k.i2;
        if (atyp_ == AnalysisType::Voltage) { return tx.atten_ * (Z * i_k + v_k); }
        if (effStep == k) { return tx.atten_ * (cZPhi * i_k + v_k); }
        const auto&  h_k1 = hist[(m - 1) % hSize];
        const double v_k1 = isPort2 ? h_k1.v1 : h_k1.v2;
        if (effStep == k + 1) { return tx.atten_ * (cZPhi * i_k + v_k - (4.0 / 3.0) * v_k1); }
        const auto&  h_k2 = hist[(m - 2) % hSize];
        const double v_k2 = isPort2 ? h_k2.v1 : h_k2.v2;
        return tx.atten_ * (cZPhi * i_k + v_k - (4.0 / 3.0) * v_k1 + (1.0 / 3.0) * v_k2);
    };

#ifdef _OPENMP
    const int nThreads
            = parallel_ ? std::min<int>(16, std::min<int>(omp_get_max_threads(), static_cast<int>(nParts))) : 1;
#endif

    bool windowNeedsTR = false;
    bool windowSingErr = false;

#ifdef _OPENMP
#pragma omp parallel num_threads(nThreads) if (parallel_)
#endif
    {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t p = 0; p < nParts; ++p) {
            for (int64_t globR : nodalPartitions_[p].traceGlobalRows) {
                if (eventsOnly_ && globR >= 0 && globR < static_cast<int64_t>(useEventTracker_.size())
                    && useEventTracker_[globR]) {
                    continue;
                }
                results.xVector[globR]->resize(static_cast<size_t>(numKeptSteps_), 0.0);
            }
        }
        for (int64_t i0 = 0; i0 < simSize_; i0 += windowSize_) {
            const int64_t i1 = std::min<int64_t>(simSize_, i0 + windowSize_);
            const int64_t w  = i1 - i0;

#ifdef _OPENMP
#pragma omp single
#endif
            {
                if (!minOut_) { bar.update(static_cast<float>(i0)); }

                // 1. Pre-evaluate sources for the window [i0 - 2, i1)
                if (numSrc > 0) {
                    for (int64_t s = -2; s < w; ++s) {
                        const int64_t stepIdx = i0 + s;
                        const double  t       = (stepIdx >= 0) ? (stepIdx * stepSize_) : 0.0;
                        double*       row     = srcWin.data() + (s + 2) * numSrc;
                        if (stepIdx >= 0) {
                            for (int64_t srcIdx = 0; srcIdx < numSrc; ++srcIdx) {
                                row[srcIdx] = mObj.sourcegen[srcIdx].value(t);
                            }
                        } else {
                            std::fill(row, row + numSrc, 0.0);
                        }
                    }
                }

                // 2. Pre-evaluate Dirichlet VS and PS RHS values across [i0, i1)
                for (auto& vs : nodalVSs_) {
                    if (!nodalIsDirichletRed_[vs.curIdx]) { continue; }
                    const int32_t dRed = vs.curIdx;
                    for (int64_t s = 0; s < w; ++s) {
                        const double srcVal = srcWin[(s + 2) * numSrc + vs.srcIdx];
                        double       bVal   = 0.0;
                        if (atyp_ == AnalysisType::Voltage) {
                            bVal = srcVal;
                        } else {
                            bVal   = ((2.0 * stepSize_) / (3.0 * Constants::SIGMA)) * srcVal + (4.0 / 3.0) * vs.pn1
                                     - (1.0 / 3.0) * vs.pn2;
                            vs.pn2 = vs.pn1;
                            vs.pn1 = bVal;
                        }
                        dirichletB[static_cast<size_t>(dRed) * windowSize_ + s] = bVal;
                    }
                }
                for (const auto& ps : nodalPSs_) {
                    if (!nodalIsDirichletRed_[ps.curIdx]) { continue; }
                    const int32_t dRed = ps.curIdx;
                    for (int64_t s = 0; s < w; ++s) {
                        const int64_t i    = i0 + s;
                        const double  s0   = srcWin[(s + 2) * numSrc + ps.srcIdx];
                        double        bVal = 0.0;
                        if (atyp_ == AnalysisType::Phase) {
                            bVal = s0;
                        } else if (i == 0) {
                            bVal = (Constants::SIGMA / stepSize_) * ((3.0 / 2.0) * s0);
                        } else if (i == 1) {
                            const double s1 = srcWin[(s + 1) * numSrc + ps.srcIdx];
                            bVal            = (Constants::SIGMA / stepSize_) * ((3.0 / 2.0) * s0 - 2.0 * s1);
                        } else {
                            const double s1 = srcWin[(s + 1) * numSrc + ps.srcIdx];
                            const double s2 = srcWin[s * numSrc + ps.srcIdx];
                            bVal = (Constants::SIGMA / stepSize_) * ((3.0 / 2.0) * s0 - 2.0 * s1 + 0.5 * s2);
                        }
                        dirichletB[static_cast<size_t>(dRed) * windowSize_ + s] = bVal;
                    }
                }
            }

            // 3. Advance all PTL-decoupled NodalPartitions in parallel across the w-step window
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int64_t p = 0; p < nParts; ++p) {
            auto& part = nodalPartitions_[p];
            auto  read_pnx = [&](int32_t idx) -> double {
                if (idx >= 0) { return part.xLocal[idx]; }
                if (idx <= -2) { return part.xLocal[-idx - 2]; }
                return 0.0;
            };

            const size_t nJJ  = part.jjs.size();
            const size_t nRes = part.ress.size();
            const size_t nInd = part.inds.size();
            const size_t nCap = part.caps.size();
            const size_t nCS  = part.css.size();
            const size_t nVS  = part.vss.size();
            const size_t nPS  = part.pss.size();
            const size_t nCC  = part.ccvss.size();
            const size_t nVC  = part.vccss.size();
            const size_t nTH  = part.txHalves.size();

            for (int64_t s = 0; s < w; ++s) {
                if (windowNeedsTR || windowSingErr) { break; }
                const int64_t i          = i0 + s;
                const bool    checkPhase = (static_cast<double>(i) / static_cast<double>(simSize_) > 0.01);

                std::fill(part.bLocal.begin(), part.bLocal.end(), 0.0);
                for (size_t d = 0; d < part.dirLocalRows.size(); ++d) {
                    part.bLocal[part.dirLocalRows[d]]
                            = dirichletB[static_cast<size_t>(part.dirGlobalIdx[d]) * windowSize_ + s];
                }

                bool partNeedsRLU = false;
                for (size_t jIdx = 0; jIdx < nJJ; ++jIdx) {
                    GpuJJ& gj  = part.jjs[jIdx];
                    JJ&    jj  = jjs_[part.jjOrigIdx[jIdx]];
                    double pn1 = read_pnx(gj.posIdx) - read_pnx(gj.negIdx);
                    double vn1 = gj.vn1;
                    if (i > 0) {
                        if (atyp_ == AnalysisType::Voltage) {
                            vn1 = pn1;
                            pn1 = gj.gVar * (pn1 - b_[gj.varIdx]);
                        } else {
                            vn1 = gj.gVar * (pn1 - b_[gj.varIdx]);
                        }
                    }
                    gj.pn1            = pn1;
                    gj.vn1            = vn1;
                    const double v0   = (5.0 / 2.0) * vn1 - 2.0 * gj.vn2 + (1.0 / 2.0) * gj.vn3;
                    const double phi0 = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gj.pn2
                                        + ((1.0 / Constants::SIGMA) * ((2.0 * stepSize_) / 3.0)) * v0;
                    gj.phi0 = phi0;
                    if (checkPhase && std::abs(phi0 - pn1) > (0.20 * 2.0 * Constants::PI)) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                        windowNeedsTR = true;
                        break;
                    }
                    double bVar = 0.0;
                    if (atyp_ == AnalysisType::Voltage) {
                        bVar = Constants::SIGMA
                               * (-(2.0 / stepSize_) * pn1 + (1.0 / (2.0 * stepSize_)) * gj.pn2);
                    } else {
                        bVar = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gj.pn2;
                    }
                    b_[gj.varIdx] = bVar;
                    gj.pn4        = gj.pn3;
                    gj.pn3        = gj.pn2;
                    gj.pn2        = pn1;
                    gj.vn6        = gj.vn5;
                    gj.vn5        = gj.vn4;
                    gj.vn4        = gj.vn3;
                    gj.vn3        = gj.vn2;
                    if (gj.rtype == 1 && jj.update_value(v0)) {
                        const double newNz  = jj.matrixInfo.nonZeros_.back();
                        const double oldG   = -gj.gScale / gj.curNzVal;
                        const double newG   = -gj.gScale / newNz;
                        const double deltaG = newG - oldG;
                        gj.curNzVal         = newNz;
                        if (gj.nzIdxPP >= 0) { part.nz[gj.nzIdxPP] += deltaG; }
                        if (gj.nzIdxQQ >= 0) { part.nz[gj.nzIdxQQ] += deltaG; }
                        if (gj.nzIdxPQ >= 0) { part.nz[gj.nzIdxPQ] -= deltaG; }
                        if (gj.nzIdxQP >= 0) { part.nz[gj.nzIdxQP] -= deltaG; }
                        partNeedsRLU = true;
                    }
                    // update_value also sets the transition branch's offset current it_ (its sign follows v0), which
                    // can change while the conductance does not; the current RHS below reads gj.it, so copy it here.
                    if (gj.rtype == 1) { gj.it = jj.it_; }
                    double ic_sin_phi = 0.0;
                    if (gj.cprLen == 1) {
                        ic_sin_phi = gj.ic * (gj.cpr[0] * std::sin(phi0 - gj.phiOff));
                    } else {
                        for (int harm = 0; harm < gj.cprLen; ++harm) {
                            ic_sin_phi += gj.ic * (gj.cpr[harm] * std::sin((harm + 1) * (phi0 - gj.phiOff)));
                        }
                    }
                    double bCur = 0.0;
                    if (gj.tDep != 0) {
                        ic_sin_phi = JJ::tdep_supercurrent(gj.cpr, gj.cprLen, phi0, gj.phiOff, gj.d, gj.t, gj.del, gj.rn);
                    }
                    bCur = gj.curNzVal
                           * (ic_sin_phi - (((2.0 * gj.c) / stepSize_) * vn1)
                              + ((gj.c / (2.0 * stepSize_)) * gj.vn2) + gj.it);
                    b_[gj.curIdx]     = bCur;
                    gj.vn2            = vn1;
                    const double gCur = -1.0 / gj.curNzVal;
                    const double gJ   = gj.gScale * gCur;
                    const double jJJ  = (atyp_ == AnalysisType::Voltage) ? (gCur * bCur) : (gCur * bCur + gJ * bVar);
                    if (gj.posIdx >= 0) { part.bLocal[gj.posIdx] += jJJ; }
                    if (gj.negIdx >= 0) { part.bLocal[gj.negIdx] -= jJJ; }
                }
                if (windowNeedsTR) { break; }

                if (partNeedsRLU) {
                    int64_t ok = klu_l_refactor(
                            part.rp.data(), part.ci.data(), part.nz.data(), part.symbolic, part.numeric, &part.common);
                    if (!ok) {
                        klu_l_free_numeric(&part.numeric, &part.common);
                        part.numeric = klu_l_factor(
                                part.rp.data(), part.ci.data(), part.nz.data(), part.symbolic, &part.common);
                    }
                }

                // Resistors (Phase mode)
                if (atyp_ == AnalysisType::Phase) {
                    for (size_t rIdx = 0; rIdx < nRes; ++rIdx) {
                        GpuRes&      gr    = part.ress[rIdx];
                        const double vDiff = read_pnx(gr.posIdx) - read_pnx(gr.negIdx);
                        const double pn1   = gr.alpha * vDiff + (1.0 - gr.alpha) * gr.pn1;
                        const double bRes  = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gr.pn2;
                        b_[gr.curIdx]      = bRes;
                        gr.pn2             = pn1;
                        gr.pn1             = bRes;
                        const double jRes  = gr.g * bRes;
                        if (gr.posIdx >= 0) { part.bLocal[gr.posIdx] += jRes; }
                        if (gr.negIdx >= 0) { part.bLocal[gr.negIdx] -= jRes; }
                    }
                }

                // Inductors (Voltage mode)
                if (atyp_ == AnalysisType::Voltage) {
                    const double h = stepSize_;
                    for (size_t lIdx = 0; lIdx < nInd; ++lIdx) {
                        GpuInd&      gi    = part.inds[lIdx];
                        const double iPrev = (gi.g > 0.0) ? x_[gi.curIdx] : part.xLocal[gi.curIdx];
                        double       bVal  = -(2.0 * gi.L / h) * iPrev + (gi.L / (2.0 * h)) * gi.In2;
                        if (gi.g > 0.0) {
                            b_[gi.curIdx]     = bVal;
                            const double jInd = gi.g * bVal;
                            if (gi.posIdx >= 0) { part.bLocal[gi.posIdx] += jInd; }
                            if (gi.negIdx >= 0) { part.bLocal[gi.negIdx] -= jInd; }
                        } else {
                            for (int32_t m = gi.mutStart; m < gi.mutStart + gi.mutCount; ++m) {
                                const GpuMut& gm    = part.muts[m];
                                const GpuInd& other = part.inds[gm.targetIndIdx];
                                const double  oPrev = (other.g > 0.0) ? x_[other.curIdx] : part.xLocal[other.curIdx];
                                bVal               += -(2.0 * gm.M / h) * oPrev + (gm.M / (2.0 * h)) * other.In2;
                            }
                            part.bLocal[gi.curIdx] = bVal;
                        }
                    }
                    for (size_t lIdx = 0; lIdx < nInd; ++lIdx) {
                        GpuInd& gi = part.inds[lIdx];
                        gi.In4     = gi.In3;
                        gi.In3     = gi.In2;
                        gi.In2     = (gi.g > 0.0) ? x_[gi.curIdx] : part.xLocal[gi.curIdx];
                    }
                }

                // Capacitors
                for (size_t cIdx = 0; cIdx < nCap; ++cIdx) {
                    GpuCap&      gc   = part.caps[cIdx];
                    const double pn1  = read_pnx(gc.posIdx) - read_pnx(gc.negIdx);
                    double       bCap = 0.0;
                    if (atyp_ == AnalysisType::Voltage) {
                        bCap = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * gc.pn2;
                    } else {
                        bCap = (8.0 / 3.0) * pn1 - (22.0 / 9.0) * gc.pn2 + (8.0 / 9.0) * gc.pn3
                               - (1.0 / 9.0) * gc.pn4;
                        gc.pn4 = gc.pn3;
                        gc.pn3 = gc.pn2;
                    }
                    gc.pn2            = pn1;
                    gc.pn1            = pn1;
                    b_[gc.curIdx]     = bCap;
                    const double jCap = gc.g * bCap;
                    if (gc.posIdx >= 0) { part.bLocal[gc.posIdx] += jCap; }
                    if (gc.negIdx >= 0) { part.bLocal[gc.negIdx] -= jCap; }
                }

                // Current Sources
                for (size_t cIdx = 0; cIdx < nCS; ++cIdx) {
                    const GpuCS& cs     = part.css[cIdx];
                    const double srcVal = srcWin[(s + 2) * numSrc + cs.srcIdx];
                    if (cs.posIdx >= 0) { part.bLocal[cs.posIdx] -= srcVal; }
                    if (cs.negIdx >= 0) { part.bLocal[cs.negIdx] += srcVal; }
                }

                // Non-Dirichlet Voltage Sources
                for (size_t vIdx = 0; vIdx < nVS; ++vIdx) {
                    GpuVS&       vs     = part.vss[vIdx];
                    const double srcVal = srcWin[(s + 2) * numSrc + vs.srcIdx];
                    if (atyp_ == AnalysisType::Voltage) {
                        part.bLocal[vs.curIdx] = srcVal;
                    } else {
                        const double pn1       = read_pnx(vs.posIdx) - read_pnx(vs.negIdx);
                        part.bLocal[vs.curIdx] = ((2.0 * stepSize_) / (3.0 * Constants::SIGMA)) * srcVal
                                                 + (4.0 / 3.0) * pn1 - (1.0 / 3.0) * vs.pn2;
                        vs.pn2 = pn1;
                        vs.pn1 = pn1;
                    }
                }

                // Non-Dirichlet Phase Sources
                for (size_t pIdx = 0; pIdx < nPS; ++pIdx) {
                    const GpuPS& ps = part.pss[pIdx];
                    const double s0 = srcWin[(s + 2) * numSrc + ps.srcIdx];
                    if (atyp_ == AnalysisType::Phase) {
                        part.bLocal[ps.curIdx] = s0;
                    } else if (i == 0) {
                        part.bLocal[ps.curIdx] = (Constants::SIGMA / stepSize_) * ((3.0 / 2.0) * s0);
                    } else if (i == 1) {
                        const double s1        = srcWin[(s + 1) * numSrc + ps.srcIdx];
                        part.bLocal[ps.curIdx] = (Constants::SIGMA / stepSize_) * ((3.0 / 2.0) * s0 - 2.0 * s1);
                    } else {
                        const double s1        = srcWin[(s + 1) * numSrc + ps.srcIdx];
                        const double s2        = srcWin[s * numSrc + ps.srcIdx];
                        part.bLocal[ps.curIdx] = (Constants::SIGMA / stepSize_)
                                                 * ((3.0 / 2.0) * s0 - 2.0 * s1 + 0.5 * s2);
                    }
                }

                // CCVS & VCCS (Phase mode)
                if (atyp_ == AnalysisType::Phase) {
                    for (size_t idx = 0; idx < nCC; ++idx) {
                        GpuCCVS&     cc        = part.ccvss[idx];
                        const double pn1       = read_pnx(cc.posIdx) - read_pnx(cc.negIdx);
                        part.bLocal[cc.curIdx] = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * cc.pn2;
                        cc.pn2                 = pn1;
                        cc.pn1                 = pn1;
                    }
                    for (size_t idx = 0; idx < nVC; ++idx) {
                        GpuVCCS&     vc        = part.vccss[idx];
                        const double pn1       = read_pnx(vc.posIdx2) - read_pnx(vc.negIdx2);
                        part.bLocal[vc.curIdx] = (4.0 / 3.0) * pn1 - (1.0 / 3.0) * vc.pn2;
                        vc.pn2                 = pn1;
                        vc.pn1                 = pn1;
                    }
                }

                // Transmission Lines
                for (size_t thIdx = 0; thIdx < nTH; ++thIdx) {
                    const GpuTxHalf& th  = part.txHalves[thIdx];
                    const auto&      tx  = txlines_[th.txIdx];
                    const double     rem = eval_tx_rem(tx, tx.loadedSteps_ + i, th.isPort2 != 0);
                    double           bTx = rem;
                    if (atyp_ == AnalysisType::Phase) { bTx += (4.0 / 3.0) * th.n1 - (1.0 / 3.0) * th.n2; }
                    b_[th.curIdx]    = bTx;
                    const double jTx = th.g * bTx;
                    if (th.posIdx >= 0) { part.bLocal[th.posIdx] += jTx; }
                    if (th.negIdx >= 0) { part.bLocal[th.negIdx] -= jTx; }
                }

                // Solve partition reduced system
                std::copy(part.bLocal.begin(), part.bLocal.end(), part.xLocal.begin());
                int64_t ok = klu_l_tsolve(
                        part.symbolic, part.numeric, part.n, 1, part.xLocal.data(), &part.common);
                if (!ok) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                    windowSingErr = true;
                    break;
                }

                // Reconstruct eliminated uncoupled inductor currents in Voltage mode
                if (atyp_ == AnalysisType::Voltage) {
                    for (size_t lIdx = 0; lIdx < nInd; ++lIdx) {
                        const GpuInd& gi = part.inds[lIdx];
                        if (gi.g > 0.0) {
                            const double vDiff = read_pnx(gi.posIdx) - read_pnx(gi.negIdx);
                            x_[gi.curIdx]      = gi.g * (vDiff - b_[gi.curIdx]);
                        }
                    }
                }

                // Record transmission line history and update port state
                for (size_t thIdx = 0; thIdx < nTH; ++thIdx) {
                    GpuTxHalf&    th    = part.txHalves[thIdx];
                    auto&         tx    = txlines_[th.txIdx];
                    const double  vPort = read_pnx(th.posIdx) - read_pnx(th.negIdx);
                    const double  iPort = th.g * (vPort - b_[th.curIdx]);
                    const int64_t slot  = (tx.loadedSteps_ + i) % tx.histSize_;
                    if (th.isPort2 == 0) {
                        tx.hist_[slot].v1 = vPort;
                        tx.hist_[slot].i1 = iPort;
                    } else {
                        tx.hist_[slot].v2 = vPort;
                        tx.hist_[slot].i2 = iPort;
                    }
                    if (atyp_ == AnalysisType::Phase) {
                        th.n2 = th.n1;
                        th.n1 = vPort;
                    }
                }

                // Store kept trace outputs for step i
                const int32_t kSlot = keptSlot_[i];
                if (kSlot >= 0) {
                    for (size_t tIdx = 0; tIdx < part.relTraces.size(); ++tIdx) {
                        const GpuRelTrace& tr    = part.relTraces[tIdx];
                        const int64_t      globR = part.traceGlobalRows[tIdx];
                        double             val   = 0.0;
                        if (tr.traceType == 0) {
                            val = (tr.localAbsIdx >= 0 && tr.localAbsIdx < part.n) ? part.xLocal[tr.localAbsIdx] : 0.0;
                        } else {
                            const double vDiff = read_pnx(tr.posIdx) - read_pnx(tr.negIdx);
                            if (tr.traceType == 1) {
                                const GpuJJ& jj = part.jjs[tr.jjIdx];
                                val             = jj.gVar * (vDiff - b_[jj.varIdx]);
                            } else if (tr.traceType == 2) {
                                const GpuJJ& jj   = part.jjs[tr.jjIdx];
                                const double gCur = -1.0 / jj.curNzVal;
                                const double gJ   = jj.gScale * gCur;
                                const double jJJ  = (atyp_ == AnalysisType::Voltage)
                                                            ? (gCur * b_[jj.curIdx])
                                                            : (gCur * b_[jj.curIdx] + gJ * b_[jj.varIdx]);
                                val               = gJ * vDiff - jJJ;
                            } else if (tr.traceType == 3) {
                                val = tr.gBranch * (vDiff - b_[tr.localAbsIdx]);
                            } else if (tr.traceType == 4) {
                                val = vDiff;
                            }
                        }
                        if (eventsOnly_ && globR >= 0 && globR < static_cast<int64_t>(useEventTracker_.size())
                            && useEventTracker_[globR]) {
                            record_inloop_event(globR, kSlot, val);
                        } else {
                            (*results.xVector[globR])[kSlot] = val;
                        }
                    }
                }
            }
        }
        if (windowNeedsTR || windowSingErr) { break; }
        }
    }
    if (windowSingErr) { Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR); }
    if (windowNeedsTR) {
        needsTR_ = true;
        if (!minOut_) {
            bar.complete();
            std::cout << "\n";
        }
        return;
    }

    if (!minOut_) {
        bar.complete();
        std::cout << "\n";
    }
#else
    (void) mObj;
#endif
}

void Simulation::trans_sim_omp_windowed(Matrix& mObj) {
#ifndef SLU
    results.timeAxis.clear();
    results.timeAxis.reserve(static_cast<size_t>(numKeptSteps_));
    for (int64_t i = 0; i < simSize_; ++i) {
        if (keptSlot_[i] >= 0) { results.timeAxis.push_back(i * stepSize_); }
    }
    const int64_t nParts = static_cast<int64_t>(partitions_.size());
#ifdef _OPENMP
    const int nThreads = std::min<int>(16, std::min<int>(omp_get_max_threads(), static_cast<int>(nParts)));
#pragma omp parallel for schedule(dynamic, 1) num_threads(nThreads)
#endif
    for (int64_t p = 0; p < nParts; ++p) {
        for (int64_t globR : partitions_[p].traceGlobalRows) {
            if (eventsOnly_ && globR >= 0 && globR < static_cast<int64_t>(useEventTracker_.size())
                && useEventTracker_[globR]) {
                continue;
            }
            results.xVector[globR]->resize(static_cast<size_t>(numKeptSteps_), 0.0);
        }
    }

    ProgressBar bar;
    if (!minOut_) {
        bar.create_thread();
        bar.set_bar_width(30);
        bar.fill_bar_progress_with("O");
        bar.fill_bar_remainder_with(" ");
        bar.set_status_text("Simulating");
        bar.set_total(static_cast<float>(simSize_));
    }

    b_.assign(std::max(mObj.rp.size(), x_.size()), 0.0);

    const int64_t       numSrc = static_cast<int64_t>(mObj.sourcegen.size());
    std::vector<double> srcWin(static_cast<size_t>((windowSize_ + 2) * std::max<int64_t>(1, numSrc)), 0.0);

    auto eval_tx_rem = [&](const TransmissionLine& tx, int64_t effStep, bool isPort2) -> double {
        const int64_t k = tx.timestepDelay_;
        if (effStep < k) { return 0.0; }
        const double  Z     = tx.netlistInfo.value_;
        const int64_t hSize = tx.histSize_;
        const double  cZPhi = (Z / Constants::SIGMA) * ((2.0 * stepSize_) / 3.0);
        const auto&   hist  = tx.hist_;
        const double  alpha = tx.fracDelay_;
        const double  oma   = 1.0 - alpha;
        const int64_t m     = effStep - k;
        if (alpha > 0.0) {
            auto interp_rem_v = [&](int64_t idx) -> double {
                if (idx < 0) { return 0.0; }
                const auto&  h0 = hist[idx % hSize];
                const double s0 = isPort2 ? h0.v1 : h0.v2;
                if (idx < 1) { return oma * s0; }
                const auto&  h1 = hist[(idx - 1) % hSize];
                const double s1 = isPort2 ? h1.v1 : h1.v2;
                return oma * s0 + alpha * s1;
            };
            auto interp_rem_i = [&](int64_t idx) -> double {
                if (idx < 0) { return 0.0; }
                const auto&  h0 = hist[idx % hSize];
                const double s0 = isPort2 ? h0.i1 : h0.i2;
                if (idx < 1) { return oma * s0; }
                const auto&  h1 = hist[(idx - 1) % hSize];
                const double s1 = isPort2 ? h1.i1 : h1.i2;
                return oma * s0 + alpha * s1;
            };
            const double v_nk = interp_rem_v(m);
            const double i_nk = interp_rem_i(m);
            if (atyp_ == AnalysisType::Voltage) { return tx.atten_ * (Z * i_nk + v_nk); }
            return tx.atten_
                   * (cZPhi * i_nk + v_nk - (4.0 / 3.0) * interp_rem_v(m - 1) + (1.0 / 3.0) * interp_rem_v(m - 2));
        }
        const auto&  h_k = hist[m % hSize];
        const double v_k = isPort2 ? h_k.v1 : h_k.v2;
        const double i_k = isPort2 ? h_k.i1 : h_k.i2;
        if (atyp_ == AnalysisType::Voltage) { return tx.atten_ * (Z * i_k + v_k); }
        if (effStep == k) { return tx.atten_ * (cZPhi * i_k + v_k); }
        const auto&  h_k1 = hist[(m - 1) % hSize];
        const double v_k1 = isPort2 ? h_k1.v1 : h_k1.v2;
        if (effStep == k + 1) { return tx.atten_ * (cZPhi * i_k + v_k - (4.0 / 3.0) * v_k1); }
        const auto&  h_k2 = hist[(m - 2) % hSize];
        const double v_k2 = isPort2 ? h_k2.v1 : h_k2.v2;
        return tx.atten_ * (cZPhi * i_k + v_k - (4.0 / 3.0) * v_k1 + (1.0 / 3.0) * v_k2);
    };

    std::vector<std::vector<double>> partBLast;
    std::vector<uint8_t>             partHasLast;
    int64_t                          totalBypassedSolves = 0;
    if (bypass_) {
        partBLast.resize(static_cast<size_t>(nParts));
        partHasLast.assign(static_cast<size_t>(nParts), 0);
        for (int64_t p = 0; p < nParts; ++p) {
            partBLast[p].assign(static_cast<size_t>(partitions_[p].n), 0.0);
        }
    }

    for (int64_t i0 = 0; i0 < simSize_; i0 += windowSize_) {
        if (!minOut_) { bar.update(static_cast<float>(i0)); }
        const int64_t i1 = std::min<int64_t>(simSize_, i0 + windowSize_);
        const int64_t w  = i1 - i0;

        // 1. Pre-evaluate sources for the window [i0 - 2, i1)
        if (numSrc > 0) {
            for (int64_t s = -2; s < w; ++s) {
                const int64_t stepIdx = i0 + s;
                const double  t       = (stepIdx >= 0) ? (stepIdx * stepSize_) : 0.0;
                double*       row     = srcWin.data() + (s + 2) * numSrc;
                if (stepIdx >= 0) {
                    for (int64_t srcIdx = 0; srcIdx < numSrc; ++srcIdx) {
                        row[srcIdx] = mObj.sourcegen[srcIdx].value(t);
                    }
                } else {
                    std::fill(row, row + numSrc, 0.0);
                }
            }
        }

        // 2. Advance all PTL-decoupled partitions in parallel across the entire w-step window
        bool windowNeedsTR = false;
        bool windowSingErr = false;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nThreads) reduction(|| : windowNeedsTR, windowSingErr) reduction(+ : totalBypassedSolves)
#endif
        for (int64_t p = 0; p < nParts; ++p) {
            auto& part = partitions_[p];
            for (int64_t s = 0; s < w; ++s) {
                if (windowNeedsTR || windowSingErr) { break; }
                const int64_t i          = i0 + s;
                const bool    checkPhase = (static_cast<double>(i) / static_cast<double>(simSize_) > 0.01);
                double        maxJJV0    = 0.0;

                for (int64_t globR : part.globalRows) { b_[globR] = 0.0; }

                // JJs
                for (int64_t jIdx : part.jjIndices) {
                    auto&       temp  = jjs_[jIdx];
                    const auto& model = temp.model_;
                    if (temp.indexInfo.posIndex_ && !temp.indexInfo.negIndex_) {
                        temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
                    } else if (!temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                        temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
                    } else if (temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                        temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
                    } else {
                        temp.pn1_ = 0.0;
                    }
                    if (i > 0) {
                        if (atyp_ == AnalysisType::Voltage) {
                            temp.vn1_ = temp.pn1_;
                            temp.pn1_ = x_[temp.variableIndex_];
                        } else if (atyp_ == AnalysisType::Phase) {
                            temp.vn1_ = x_[temp.variableIndex_];
                        }
                    }
                    const double v0 = (5.0 / 2.0) * temp.vn1_ - 2.0 * temp.vn2_ + (1.0 / 2.0) * temp.vn3_;
                    maxJJV0         = std::max(maxJJV0, std::abs(v0));
                    temp.phi0_      = (4.0 / 3.0) * temp.pn1_ - (1.0 / 3.0) * temp.pn2_
                                 + ((1.0 / Constants::SIGMA) * ((2.0 * stepSize_) / 3.0)) * v0;
                    if (checkPhase && std::abs(temp.phi0_ - temp.pn1_) > (0.20 * 2.0 * Constants::PI)) {
                        windowNeedsTR = true;
                        break;
                    }
                    if (atyp_ == AnalysisType::Voltage) {
                        b_[temp.variableIndex_] = Constants::SIGMA
                                                  * (-(2.0 / stepSize_) * temp.pn1_
                                                     + (1.0 / (2.0 * stepSize_)) * temp.pn2_);
                    } else if (atyp_ == AnalysisType::Phase) {
                        b_[temp.variableIndex_] = (4.0 / 3.0) * temp.pn1_ - (1.0 / 3.0) * temp.pn2_;
                    }
                    temp.pn4_ = temp.pn3_;
                    temp.pn3_ = temp.pn2_;
                    temp.pn2_ = temp.pn1_;
                    temp.vn6_ = temp.vn5_;
                    temp.vn5_ = temp.vn4_;
                    temp.vn4_ = temp.vn3_;
                    temp.vn3_ = temp.vn2_;
                    if (model.rtype() == 1) {
                        if (temp.update_value(v0)) {
                            const double newNz            = temp.matrixInfo.nonZeros_.back();
                            mObj.nz[temp.nzBackIndex_]    = newNz;
                            part.nz[jjPartNzIdx_[jIdx]]   = newNz;
                            part.needsLU                  = true;
                        }
                    }
                    const auto&  cpr        = model.cpr();
                    const double phiOff     = model.phiOff();
                    const double ic         = model.ic();
                    double       ic_sin_phi = 0.0;
                    if (cpr.size() == 1) {
                        ic_sin_phi += ic * (cpr[0] * std::sin(1.0 * (temp.phi0_ - phiOff)));
                    } else {
                        for (int harm = 0; harm < static_cast<int>(cpr.size()); ++harm) {
                            ic_sin_phi += ic * (cpr[harm] * std::sin((harm + 1) * (temp.phi0_ - phiOff)));
                        }
                    }
                    temp.cTerm_ = -(((2.0 * model.c()) / stepSize_) * temp.vn1_)
                                  + ((model.c() / (2.0 * stepSize_)) * temp.vn2_);
                    if (model.tDep()) {
                        ic_sin_phi = JJ::tdep_supercurrent(cpr.data(), static_cast<int>(cpr.size()), temp.phi0_, phiOff, model.d(), model.t(), temp.del_, model.rn());
                    }
                    b_[temp.indexInfo.currentIndex_.value()]
                            = (temp.matrixInfo.nonZeros_.back())
                              * (ic_sin_phi - (((2.0 * model.c()) / stepSize_) * temp.vn1_)
                                 + ((model.c() / (2.0 * stepSize_)) * temp.vn2_) + temp.it_);
                    temp.vn2_ = temp.vn1_;
                }
                if (windowNeedsTR) { break; }

                if (part.needsLU) {
                    int64_t ok = klu_l_refactor(&part.rp.front(),
                                                &part.ci.front(),
                                                &part.nz.front(),
                                                part.symbolic,
                                                part.numeric,
                                                &part.common);
                    if (!ok) {
                        klu_l_free_numeric(&part.numeric, &part.common);
                        part.numeric = klu_l_factor(&part.rp.front(),
                                                    &part.ci.front(),
                                                    &part.nz.front(),
                                                    part.symbolic,
                                                    &part.common);
                    }
                    part.needsLU = false;
                    if (bypass_) { partHasLast[p] = 0; }
                }

                // Current Sources
                for (int64_t cIdx : part.csIndices) {
                    const auto&  cs     = mObj.components.currentsources[cIdx];
                    const double srcVal = srcWin[(s + 2) * numSrc + cs.sourceIndex_];
                    if (cs.indexInfo.nodeConfig_ == NodeConfig::POSGND) {
                        b_[cs.indexInfo.posIndex_.value()] -= srcVal;
                    } else if (cs.indexInfo.nodeConfig_ == NodeConfig::GNDNEG) {
                        b_[cs.indexInfo.negIndex_.value()] += srcVal;
                    } else if (cs.indexInfo.nodeConfig_ == NodeConfig::POSNEG) {
                        b_[cs.indexInfo.posIndex_.value()] -= srcVal;
                        b_[cs.indexInfo.negIndex_.value()] += srcVal;
                    }
                }

                // Resistors (Phase mode)
                if (atyp_ == AnalysisType::Phase) {
                    for (int64_t rIdx : part.resIndices) {
                        auto&       temp = resistors_[rIdx];
                        NodeConfig& nc   = temp.indexInfo.nodeConfig_;
                        if (nc == NodeConfig::POSGND) {
                            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
                        } else if (nc == NodeConfig::GNDNEG) {
                            temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
                        } else if (nc == NodeConfig::POSNEG) {
                            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
                        } else {
                            temp.pn1_ = 0.0;
                        }
                        b_[temp.indexInfo.currentIndex_.value()] = (4.0 / 3.0) * temp.pn1_ - (1.0 / 3.0) * temp.pn2_;
                        temp.pn4_                                = temp.pn3_;
                        temp.pn3_                                = temp.pn2_;
                        temp.pn2_                                = temp.pn1_;
                    }
                }

                // Inductors (Voltage mode)
                if (atyp_ == AnalysisType::Voltage) {
                    const double h = stepSize_;
                    for (int64_t lIdx : part.indIndices) {
                        auto&         temp   = inductors_[lIdx];
                        const int64_t curIdx = temp.indexInfo.currentIndex_.value();
                        b_[curIdx]           = -(2.0 * temp.netlistInfo.value_ / h) * x_[curIdx]
                                     + ((temp.netlistInfo.value_ / (2.0 * h)) * temp.In2_);
                        for (const auto& m : temp.get_mutualInductance()) {
                            Inductor& mi  = inductors_[m.first];
                            b_[curIdx]   += (-((2.0 * m.second) / h) * x_[mi.indexInfo.currentIndex_.value()]
                                           + (m.second / (2.0 * h)) * mi.In2_);
                        }
                    }
                    // Shift after every branch has read the preceding currents (coupled branches; as the other loops).
                    for (int64_t lIdx : part.indIndices) {
                        auto& temp = inductors_[lIdx];
                        temp.In4_  = temp.In3_;
                        temp.In3_  = temp.In2_;
                        temp.In2_  = x_[temp.indexInfo.currentIndex_.value()];
                    }
                }

                // Capacitors
                for (int64_t cIdx : part.capIndices) {
                    auto& temp = capacitors_[cIdx];
                    if (temp.indexInfo.posIndex_ && !temp.indexInfo.negIndex_) {
                        temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
                    } else if (!temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                        temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
                    } else if (temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                        temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
                    } else {
                        temp.pn1_ = 0.0;
                    }
                    if (atyp_ == AnalysisType::Voltage) {
                        b_[temp.indexInfo.currentIndex_.value()] = (4.0 / 3.0) * temp.pn1_ - (1.0 / 3.0) * temp.pn2_;
                    } else if (atyp_ == AnalysisType::Phase) {
                        b_[temp.indexInfo.currentIndex_.value()] = (8.0 / 3.0) * temp.pn1_ - (22.0 / 9.0) * temp.pn2_
                                                                   + (8.0 / 9.0) * temp.pn3_ - (1.0 / 9.0) * temp.pn4_;
                        temp.pn7_ = temp.pn6_;
                        temp.pn6_ = temp.pn5_;
                        temp.pn5_ = temp.pn4_;
                        temp.pn4_ = temp.pn3_;
                        temp.pn3_ = temp.pn2_;
                    }
                    temp.pn2_ = temp.pn1_;
                }

                // Voltage Sources
                for (int64_t vIdx : part.vsIndices) {
                    auto&              temp   = vsources_[vIdx];
                    JoSIM::NodeConfig& nc     = temp.indexInfo.nodeConfig_;
                    const double       srcVal = srcWin[(s + 2) * numSrc + temp.sourceIndex_];
                    if (atyp_ == AnalysisType::Voltage) {
                        b_[temp.indexInfo.currentIndex_.value()] = srcVal;
                    } else if (atyp_ == AnalysisType::Phase) {
                        if (nc == NodeConfig::POSGND) {
                            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
                        } else if (nc == NodeConfig::GNDNEG) {
                            temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
                        } else if (nc == NodeConfig::POSNEG) {
                            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
                        } else {
                            temp.pn1_ = 0.0;
                        }
                        b_[temp.indexInfo.currentIndex_.value()]
                                = ((2.0 * stepSize_) / (3.0 * Constants::SIGMA)) * srcVal
                                  + (4.0 / 3.0) * temp.pn1_ - (1.0 / 3.0) * temp.pn2_;
                        temp.pn4_ = temp.pn3_;
                        temp.pn3_ = temp.pn2_;
                        temp.pn2_ = temp.pn1_;
                    }
                }

                // Phase Sources
                for (int64_t pIdx : part.psIndices) {
                    auto&        temp = psources_[pIdx];
                    const double s0   = srcWin[(s + 2) * numSrc + temp.sourceIndex_];
                    if (atyp_ == AnalysisType::Phase) {
                        b_[temp.indexInfo.currentIndex_.value()] = s0;
                    } else if (atyp_ == AnalysisType::Voltage) {
                        if (i == 0) {
                            b_[temp.indexInfo.currentIndex_.value()]
                                    = (Constants::SIGMA / stepSize_) * ((3.0 / 2.0) * s0);
                        } else if (i == 1) {
                            const double s1 = srcWin[(s + 1) * numSrc + temp.sourceIndex_];
                            b_[temp.indexInfo.currentIndex_.value()]
                                    = (Constants::SIGMA / stepSize_) * ((3.0 / 2.0) * s0 - 2.0 * s1);
                        } else {
                            const double s1 = srcWin[(s + 1) * numSrc + temp.sourceIndex_];
                            const double s2 = srcWin[s * numSrc + temp.sourceIndex_];
                            b_[temp.indexInfo.currentIndex_.value()]
                                    = (Constants::SIGMA / stepSize_) * ((3.0 / 2.0) * s0 - 2.0 * s1 + 0.5 * s2);
                        }
                    }
                }

                // CCVS & VCCS (Phase mode)
                if (atyp_ == AnalysisType::Phase) {
                    for (int64_t idx : part.ccvsIndices) {
                        auto& temp = ccvss_[idx];
                        if (temp.indexInfo.posIndex_ && !temp.indexInfo.negIndex_) {
                            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
                        } else if (!temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                            temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
                        } else if (temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
                        } else {
                            temp.pn1_ = 0.0;
                        }
                        b_[temp.indexInfo.currentIndex_.value()] = (4.0 / 3.0) * temp.pn1_ - (1.0 / 3.0) * temp.pn2_;
                        temp.pn4_                                = temp.pn3_;
                        temp.pn3_                                = temp.pn2_;
                        temp.pn2_                                = temp.pn1_;
                    }
                    for (int64_t idx : part.vccsIndices) {
                        auto& temp = vccss_[idx];
                        if (temp.posIndex2_ && !temp.negIndex2_) {
                            temp.pn1_ = x_[temp.posIndex2_.value()];
                        } else if (!temp.posIndex2_ && temp.negIndex2_) {
                            temp.pn1_ = -x_[temp.negIndex2_.value()];
                        } else if (temp.posIndex2_ && temp.negIndex2_) {
                            temp.pn1_ = x_[temp.posIndex2_.value()] - x_[temp.negIndex2_.value()];
                        } else {
                            temp.pn1_ = 0.0;
                        }
                        b_[temp.indexInfo.currentIndex_.value()] = (4.0 / 3.0) * temp.pn1_ - (1.0 / 3.0) * temp.pn2_;
                        temp.pn4_                                = temp.pn3_;
                        temp.pn3_                                = temp.pn2_;
                        temp.pn2_                                = temp.pn1_;
                    }
                }

                // Transmission Line Port Halves (RHS setup)
                for (int64_t tIdx : part.txPort1Indices) {
                    auto&        tx  = txlines_[tIdx];
                    const double rem = eval_tx_rem(tx, tx.loadedSteps_ + i, false);
                    if (atyp_ == AnalysisType::Voltage) {
                        b_[tx.indexInfo.currentIndex_.value()] = rem;
                    } else {
                        b_[tx.indexInfo.currentIndex_.value()]
                                = (4.0 / 3.0) * tx.n1_1_ - (1.0 / 3.0) * tx.n2_1_ + rem;
                    }
                }
                for (int64_t tIdx : part.txPort2Indices) {
                    auto&        tx  = txlines_[tIdx];
                    const double rem = eval_tx_rem(tx, tx.loadedSteps_ + i, true);
                    if (atyp_ == AnalysisType::Voltage) {
                        b_[tx.currentIndex2_] = rem;
                    } else {
                        b_[tx.currentIndex2_] = (4.0 / 3.0) * tx.n1_2_ - (1.0 / 3.0) * tx.n2_2_ + rem;
                    }
                }

                // Partition KLU Solve (with optional non-accumulating quiescent bypass)
                bool doSolve = true;
                if (bypass_) {
                    auto& bLastP = partBLast[p];
                    bool  sameB  = (partHasLast[p] != 0 && i > 2 && maxJJV0 <= bypassTol_);
                    for (int64_t r = 0; r < part.n; ++r) {
                        const double bVal = b_[part.globalRows[r]];
                        part.xLocal[r]    = bVal;
                        if (sameB && std::abs(bVal - bLastP[r]) > bypassTol_) { sameB = false; }
                    }
                    if (sameB) {
                        doSolve = false;
                        ++totalBypassedSolves;
                    } else {
                        std::copy(part.xLocal.begin(), part.xLocal.end(), bLastP.begin());
                        partHasLast[p] = 1;
                    }
                } else {
                    for (int64_t r = 0; r < part.n; ++r) { part.xLocal[r] = b_[part.globalRows[r]]; }
                }
                if (doSolve) {
                    int64_t ok = klu_l_tsolve(
                            part.symbolic, part.numeric, part.n, 1, part.xLocal.data(), &part.common);
                    if (!ok) {
                        windowSingErr = true;
                        break;
                    }
                    for (int64_t r = 0; r < part.n; ++r) { x_[part.globalRows[r]] = part.xLocal[r]; }
                }

                // Record completed step i into transmission line circular history and shift local port state
                for (int64_t tIdx : part.txPort1Indices) {
                    auto&             tx   = txlines_[tIdx];
                    JoSIM::NodeConfig nc   = tx.indexInfo.nodeConfig_;
                    double            v1   = 0.0;
                    if (nc == NodeConfig::POSGND) {
                        v1 = x_[tx.indexInfo.posIndex_.value()];
                    } else if (nc == NodeConfig::GNDNEG) {
                        v1 = -x_[tx.indexInfo.negIndex_.value()];
                    } else if (nc == NodeConfig::POSNEG) {
                        v1 = x_[tx.indexInfo.posIndex_.value()] - x_[tx.indexInfo.negIndex_.value()];
                    }
                    const int64_t slot    = (tx.loadedSteps_ + i) % tx.histSize_;
                    tx.hist_[slot].v1     = v1;
                    tx.hist_[slot].i1     = x_[tx.indexInfo.currentIndex_.value()];
                    if (atyp_ == AnalysisType::Phase) {
                        tx.n2_1_ = tx.n1_1_;
                        tx.n1_1_ = v1;
                    }
                }
                for (int64_t tIdx : part.txPort2Indices) {
                    auto&             tx   = txlines_[tIdx];
                    JoSIM::NodeConfig nc2  = tx.nodeConfig2_;
                    double            v2   = 0.0;
                    if (nc2 == NodeConfig::POSGND) {
                        v2 = x_[tx.posIndex2_.value()];
                    } else if (nc2 == NodeConfig::GNDNEG) {
                        v2 = -x_[tx.negIndex2_.value()];
                    } else if (nc2 == NodeConfig::POSNEG) {
                        v2 = x_[tx.posIndex2_.value()] - x_[tx.negIndex2_.value()];
                    }
                    const int64_t slot    = (tx.loadedSteps_ + i) % tx.histSize_;
                    tx.hist_[slot].v2     = v2;
                    tx.hist_[slot].i2     = x_[tx.currentIndex2_];
                    if (atyp_ == AnalysisType::Phase) {
                        tx.n2_2_ = tx.n1_2_;
                        tx.n1_2_ = v2;
                    }
                }

                // Store kept trace outputs for step i
                const int32_t kSlot = keptSlot_[i];
                if (kSlot >= 0) {
                    for (int64_t globR : part.traceGlobalRows) {
                        if (eventsOnly_ && globR >= 0 && globR < static_cast<int64_t>(useEventTracker_.size())
                            && useEventTracker_[globR]) {
                            record_inloop_event(globR, kSlot, x_[globR]);
                        } else {
                            (*results.xVector[globR])[kSlot] = x_[globR];
                        }
                    }
                }
            }
        }
        if (windowSingErr) { Errors::simulation_errors(SimulationErrors::MATRIX_SINGULAR); }
        if (windowNeedsTR) {
            needsTR_ = true;
            if (!minOut_) {
                bar.complete();
                std::cout << "\n";
            }
            return;
        }
    }

    if (bypass_ && !minOut_) {
        const double pct = (nParts * simSize_ > 0)
                                   ? (100.0 * static_cast<double>(totalBypassedSolves)
                                      / static_cast<double>(nParts * simSize_))
                                   : 0.0;
        std::cout << "JoSIM: Quiescent partition bypass skipped " << totalBypassedSolves << " / "
                  << (nParts * simSize_) << " partition KLU solves (" << pct << "%)\n";
    }

    // Sync device states back to mObj.components.devices for callers that reuse mObj (e.g. IV)
    for (size_t idx = 0; idx < mObj.components.junctionIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.junctionIndices[idx]] = jjs_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.resistorIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.resistorIndices[idx]] = resistors_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.inductorIndices.size(); ++idx) {
        auto& dst = std::get<Inductor>(mObj.components.devices[mObj.components.inductorIndices[idx]]);
        dst.In2_  = inductors_[idx].In2_;
        dst.In3_  = inductors_[idx].In3_;
        dst.In4_  = inductors_[idx].In4_;
    }
    for (size_t idx = 0; idx < mObj.components.capacitorIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.capacitorIndices[idx]] = capacitors_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.txIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.txIndices[idx]] = txlines_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.vsIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.vsIndices[idx]] = vsources_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.psIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.psIndices[idx]] = psources_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.ccvsIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.ccvsIndices[idx]] = ccvss_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.vccsIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.vccsIndices[idx]] = vccss_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.nanowireIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.nanowireIndices[idx]] = nanowires_[idx];
    }

    if (!minOut_) {
        bar.complete();
        std::cout << "\n";
    }
#else
    (void) mObj;
#endif
}

void Simulation::trans_sim(Matrix& mObj) {
    // Ensure the b vector is sized once
    b_.assign(std::max(mObj.rp.size(), x_.size()), 0.0);
    startupRan_   = false;
    firstStepIdx_ = 0;
    capacitorIC_  = false;
    if (loadStateFile_.has_value()) {
        load_state(loadStateFile_.value(), mObj);
    } else {
        if (startup_) {
            bool nonZeroInit = hasNoiseState_ || hasIndFluxOffset_;
            if (!nonZeroInit) {
                for (const auto& jj : jjs_) {
                    if (jj.model_.phiOff() != 0.0) {
                        nonZeroInit = true;
                        break;
                    }
                }
            }
            if (!nonZeroInit) {
                for (auto& src : mObj.sourcegen) {
                    if (src.stateful() || src.value(-stepSize_) != 0.0 || src.value(0.0) != 0.0) {
                        nonZeroInit = true;
                        break;
                    }
                }
            }
            if (nonZeroInit) {
                // Stabilize the simulation before starting at t=0
                const double proposedStartup = 2 * pow(10, (abs(log10(stepSize_)) - 12) * 2 + 1);
                int64_t      startup = proposedStartup >= 1000 ? 1000 : static_cast<int64_t>(proposedStartup);
                if (startup > 1000) { startup = 1000; }
                if (!std::isfinite(static_cast<double>(startup) * stepSize_)) {
                    Errors::control_errors(ControlErrors::TRANS_ERROR, "Startup interval exceeds the supported range");
                }
                startupRan_   = true;
                firstStepIdx_ = -startup;
                for (int64_t i = -startup; i < 0; ++i) {
                    // Setup the b matrix
                    setup_b(mObj, i, i * stepSize_);
                    if (needsTR_) { return; }
                    // Solve Ax=b, storing the results in x_
                    solve_step(mObj);
                    if (needsTR_) { return; }
                    for (auto& history : results.phaseBefore) {
                        const auto   node  = x_[history.first];
                        const double phase = atyp_ == AnalysisType::Phase
                                                     ? node
                                                     : (2.0 * stepSize_ / (3.0 * Constants::SIGMA)) * node
                                                               + (4.0 / 3.0) * history.second[0]
                                                               - (1.0 / 3.0) * history.second[1];
                        history.second[1] = history.second[0];
                        history.second[0] = phase;
                    }
                }
            }
        }
        // Capacitor IC= (upstream 3.1, needs DST): the run starts from the solved initial state at t = 0.
        if (hasCapacitorIC_) {
            const size_t xSize = x_.size();
            capacitorIC_       = initialize_capacitors(mObj);
            x_.resize(xSize, 0.0); // the initial state covers the matrix rows; the loop's vector is one longer
            if (capacitorIC_) {
                sync_initial_state(mObj);
                refactor_lu(mObj);
                needsLU_ = false;
            }
        }
        if (hasInitialConditions_) {
            apply_initial_conditions(mObj);
        }
    }

#ifndef SLU
    if (mcRuns_ > 1 && nodal_ && !gpu_ && !hasJJThermalNoise_ && !hasResistorThermalNoise_
        && correctorIter_ == 0 && !saveStateFile_.has_value() && setup_cpu_nodal(mObj) && SymbolicRed_
        && NumericRed_) {
        trans_sim_mc_nodal(mObj);
        return;
    }
    if (mcRuns_ > 1 && !usePartitions_ && nanowires_.empty() && !hasJJThermalNoise_ && !hasResistorThermalNoise_
        && !mnaOnly_ && correctorIter_ == 0 && !saveStateFile_.has_value()) {
        nodal_      = false;
        eventsOnly_ = false;
        setup_partitions(mObj);
        if (usePartitions_) { factorize_lu(mObj); }
    }
    if (mcRuns_ > 1 && usePartitions_ && windowSize_ >= 1 && !hasJJThermalNoise_ && !hasResistorThermalNoise_
        && correctorIter_ == 0 && !saveStateFile_.has_value()) {
        eventsOnly_ = false;
        trans_sim_mc(mObj);
        return;
    }
    // A partitioned deck whose batch the partition loop cannot run (corrector, thermal noise, a state file) runs it on
    // the whole matrix below; it used to fall through to a single trial.
    if (mcRuns_ > 1 && usePartitions_) {
        usePartitions_ = false;
        nodal_         = false;
        factorize_lu(mObj);
    }
    if (mcRuns_ > 1 && !usePartitions_) {
        eventsOnly_     = false;
        const int64_t B = mcRuns_;
        const int64_t N = static_cast<int64_t>(mObj.rp.size()) - 1;
        results.timeAxis.clear();
        results.timeAxis.reserve(static_cast<size_t>(numKeptSteps_));
        for (int64_t i = 0; i < simSize_; ++i) {
            if (!useDecimation_ || keepStep_[i] != 0) { results.timeAxis.push_back(i * stepSize_); }
        }
        results.mcRowToSlot.assign(static_cast<size_t>(N), -1);
        std::vector<int64_t> traceGlobRows;
        if (!mObj.relevantTraces.empty()) {
            for (int64_t globR : mObj.relevantIndices) {
                if (globR >= 0 && globR < N) {
                    results.mcRowToSlot[globR] = static_cast<int32_t>(traceGlobRows.size());
                    traceGlobRows.push_back(globR);
                }
            }
        } else {
            for (int64_t globR = 0; globR < N; ++globR) {
                results.mcRowToSlot[globR] = static_cast<int32_t>(traceGlobRows.size());
                traceGlobRows.push_back(globR);
            }
        }
        const int64_t nBaseTraces = static_cast<int64_t>(traceGlobRows.size());
        results.mcTraceOut.assign(static_cast<size_t>(B * nBaseTraces * numKeptSteps_), 0.0);

        std::vector<TrialDeviceScales> trialScales;
        compute_trial_scales(mObj, trialScales);

        const auto baseNz   = mObj.nz;
        const auto baseSrcs = mObj.sourcegen;
        const auto baseX    = x_;
        const auto baseJJs  = jjs_;
        const auto baseInds = inductors_;
        const auto baseRess = resistors_;
        const auto baseCaps = capacitors_;
        const auto baseNWs  = nanowires_;
        const auto baseVSs  = vsources_;
        const auto basePSs  = psources_;
        const auto baseCCs  = ccvss_;
        const auto baseVCs  = vccss_;
        const auto baseTXs  = txlines_;
        std::vector<double> trial0FinalX;

        for (int64_t b = 0; b < B; ++b) {
            mObj.nz        = baseNz;
            mObj.sourcegen = baseSrcs;
            x_             = baseX;
            jjs_           = baseJJs;
            inductors_     = baseInds;
            resistors_     = baseRess;
            capacitors_    = baseCaps;
            nanowires_     = baseNWs;
            vsources_      = baseVSs;
            psources_      = basePSs;
            ccvss_         = baseCCs;
            vccss_         = baseVCs;
            txlines_       = baseTXs;

            const auto& ts = trialScales[b];
            for (const auto& kv : ts.srcOverrides) {
                if (kv.first >= 0 && kv.first < static_cast<int32_t>(mObj.sourcegen.size())) {
                    mObj.sourcegen[kv.first] = kv.second;
                }
            }
            for (size_t vIdx = 0; vIdx < vsources_.size(); ++vIdx) {
                if (ts.vsScale[vIdx] != 1.0) {
                    mObj.sourcegen[vsources_[vIdx].sourceIndex_].ampValues(
                            mObj.sourcegen[vsources_[vIdx].sourceIndex_].ampValues());
                    auto amps = mObj.sourcegen[vsources_[vIdx].sourceIndex_].ampValues();
                    for (double& a : amps) { a *= ts.vsScale[vIdx]; }
                    mObj.sourcegen[vsources_[vIdx].sourceIndex_].ampValues(amps);
                }
            }
            for (size_t pIdx = 0; pIdx < psources_.size(); ++pIdx) {
                if (ts.psScale[pIdx] != 1.0) {
                    auto amps = mObj.sourcegen[psources_[pIdx].sourceIndex_].ampValues();
                    for (double& a : amps) { a *= ts.psScale[pIdx]; }
                    mObj.sourcegen[psources_[pIdx].sourceIndex_].ampValues(amps);
                }
            }
            for (size_t cIdx = 0; cIdx < mObj.components.currentsources.size(); ++cIdx) {
                if (ts.csScale[cIdx] != 1.0) {
                    const size_t sIdx = mObj.components.currentsources[cIdx].sourceIndex_;
                    auto         amps = mObj.sourcegen[sIdx].ampValues();
                    for (double& a : amps) { a *= ts.csScale[cIdx]; }
                    mObj.sourcegen[sIdx].ampValues(amps);
                }
            }
            for (size_t lIdx = 0; lIdx < inductors_.size(); ++lIdx) {
                if (ts.indScale[lIdx] != 1.0) {
                    auto&         ind    = inductors_[lIdx];
                    const double  oldL   = ind.netlistInfo.value_;
                    const double  newL   = oldL * ts.indScale[lIdx];
                    ind.netlistInfo.value_ = newL;
                    const int64_t curIdx = ind.indexInfo.currentIndex_.value();
                    for (int64_t k = mObj.rp[curIdx]; k < mObj.rp[curIdx + 1]; ++k) {
                        if (mObj.ci[k] == curIdx) {
                            mObj.nz[k] = (atyp_ == AnalysisType::Voltage) ? (-(1.5 * newL / stepSize_))
                                                                          : (-(newL / Constants::SIGMA));
                            break;
                        }
                    }
                }
            }
            for (size_t rIdx = 0; rIdx < resistors_.size(); ++rIdx) {
                if (ts.resScale[rIdx] != 1.0) {
                    auto&         res    = resistors_[rIdx];
                    const double  newR   = res.netlistInfo.value_ * ts.resScale[rIdx];
                    res.netlistInfo.value_ = newR;
                    const int64_t curIdx = res.indexInfo.currentIndex_.value();
                    for (int64_t k = mObj.rp[curIdx]; k < mObj.rp[curIdx + 1]; ++k) {
                        if (mObj.ci[k] == curIdx) {
                            mObj.nz[k] = (atyp_ == AnalysisType::Voltage)
                                                 ? (-newR)
                                                 : (-((2.0 * stepSize_) / (3.0 * Constants::SIGMA)) * newR);
                            break;
                        }
                    }
                }
            }
            for (size_t cIdx = 0; cIdx < capacitors_.size(); ++cIdx) {
                if (ts.capScale[cIdx] != 1.0) {
                    auto&         cap    = capacitors_[cIdx];
                    const double  newC   = cap.netlistInfo.value_ * ts.capScale[cIdx];
                    cap.netlistInfo.value_ = newC;
                    const int64_t curIdx = cap.indexInfo.currentIndex_.value();
                    for (int64_t k = mObj.rp[curIdx]; k < mObj.rp[curIdx + 1]; ++k) {
                        if (mObj.ci[k] == curIdx) {
                            mObj.nz[k] = (atyp_ == AnalysisType::Voltage)
                                                 ? (-((2.0 * stepSize_) / (3.0 * newC)))
                                                 : (-((4.0 * stepSize_ * stepSize_)
                                                      / (9.0 * Constants::SIGMA * newC)));
                            break;
                        }
                    }
                }
            }
            for (size_t jIdx = 0; jIdx < jjs_.size(); ++jIdx) {
                if (ts.jjScale[jIdx] != 1.0) {
                    auto&        jj   = jjs_[jIdx];
                    const double area = jj.area_ * ts.jjScale[jIdx];
                    jj.model_.ic(jj.baseModel_.ic() * area);
                    jj.model_.rn(jj.baseModel_.rn() / area);
                    jj.model_.r0((jj.baseModel_.rtype() == 0) ? jj.model_.rn() : (jj.baseModel_.r0() / area));
                    jj.model_.c(jj.baseModel_.c() * area);
                    jj.gLarge_       = jj.model_.ic() / (jj.baseModel_.icFct() * jj.baseModel_.deltaV());
                    jj.negInvSubgap_ = -(1.0 / (((3.0 * jj.model_.c()) / (2.0 * stepSize_)) + (1.0 / jj.model_.r0())));
                    jj.negInvNormal_ = -(1.0 / (((3.0 * jj.model_.c()) / (2.0 * stepSize_)) + (1.0 / jj.model_.rn())));
                    jj.negInvTrans_  = -(1.0 / (((3.0 * jj.model_.c()) / (2.0 * stepSize_)) + jj.gLarge_));
                    jj.matrixInfo.nonZeros_.back()
                            = (jj.model_.rtype() == 1) ? jj.negInvSubgap_ : jj.negInvNormal_;
                    if (jj.nzBackIndex_ >= 0) {
                        mObj.nz[jj.nzBackIndex_] = jj.matrixInfo.nonZeros_.back();
                    }
                }
            }
            for (size_t nIdx = 0; nIdx < nanowires_.size(); ++nIdx) {
                if (nIdx < ts.nwScale.size() && ts.nwScale[nIdx] != 1.0) {
                    auto& nw = nanowires_[nIdx];
                    nw.apply_area_scale(ts.nwScale[nIdx], stepSize_);
                    if (nw.nzBackIndex_ >= 0) {
                        mObj.nz[nw.nzBackIndex_] = nw.matrixInfo.nonZeros_.back();
                    }
                }
            }

            refactor_lu(mObj);
            needsLU_    = false;
            subSteps_   = 1;
            subStepIdx_ = 0;
            int32_t kSlot = 0;
            for (int64_t i = 0; i < simSize_; ++i) {
                const double step = static_cast<double>(i) * stepSize_;
                setup_b(mObj, i, step);
                if (needsTR_) { break; }
                solve_step(mObj);
                if (needsTR_) { break; }
                if (!useDecimation_ || keepStep_[i] != 0) {
                    for (int64_t tIdx = 0; tIdx < nBaseTraces; ++tIdx) {
                        const int64_t globR = traceGlobRows[tIdx];
                        results.mcTraceOut[static_cast<size_t>(b * nBaseTraces + tIdx) * numKeptSteps_ + kSlot]
                                = x_[globR];
                    }
                    ++kSlot;
                }
            }
            if (needsTR_) {
                mObj.nz        = baseNz;
                mObj.sourcegen = baseSrcs;
                return;
            }
            if (b == 0) { trial0FinalX = x_; }
        }

        mObj.nz        = baseNz;
        mObj.sourcegen = baseSrcs;
        if (!trial0FinalX.empty()) { x_ = std::move(trial0FinalX); }
        for (int64_t tIdx = 0; tIdx < nBaseTraces; ++tIdx) {
            const int64_t globR = traceGlobRows[tIdx];
            if (globR >= 0 && globR < static_cast<int64_t>(results.xVector.size()) && results.xVector[globR]) {
                const double* src = results.mcTraceOut.data() + static_cast<size_t>(tIdx) * numKeptSteps_;
                results.xVector[globR]->assign(src, src + numKeptSteps_);
            }
        }
        results.mcRuns         = B;
        results.mcNumRows      = nBaseTraces;
        results.mcNumKeptSteps = numKeptSteps_;
        return;
    }
#ifdef JOSIM_CUDA
    if (gpu_) {
        if (gpuMode_ == 4) {
            if (setup_gpu_nodal(mObj) && cudaSolver_) {
                trans_sim_gpu_nodal(mObj);
                return;
            }
            if (setup_cpu_nodal(mObj) && SymbolicRed_ && NumericRed_) {
                trans_sim_nodal(mObj);
                return;
            }
        } else if (gpuMode_ == 3) {
            if (setup_gpu_monolithic_full(mObj) && cudaSolver_) {
                trans_sim_gpu_monolithic_full(mObj);
                return;
            }
        } else if (gpuMode_ == 2) {
            if (setup_gpu_monolithic(mObj) && cudaSolver_) {
                trans_sim_gpu_monolithic(mObj);
                return;
            }
        } else {
            if (setup_gpu_solver(mObj) && cudaSolver_) {
                trans_sim_gpu_windowed(mObj);
                return;
            }
            const int64_t N      = static_cast<int64_t>(mObj.rp.size()) - 1;
            const int64_t luNnz  = (Numeric_ != nullptr) ? (Numeric_->lnz + Numeric_->unz) : 0;
            const bool    mesh2D = (N >= 10000 && luNnz >= 10 * N && luNnz >= 200000);
            if (mesh2D && setup_gpu_nodal(mObj) && cudaSolver_) {
                trans_sim_gpu_nodal(mObj);
                return;
            }
            if (mesh2D && setup_gpu_monolithic_full(mObj) && cudaSolver_) {
                trans_sim_gpu_monolithic_full(mObj);
                return;
            }
            if (jjs_.size() >= 8192 && setup_gpu_monolithic(mObj) && cudaSolver_) {
                trans_sim_gpu_monolithic(mObj);
                return;
            }
        }
    }
#endif
    if (nodal_ && setup_cpu_nodal(mObj)) {
        if (useNodalPartitions_ && windowSize_ >= 2 && nodalPartitions_.size() >= 2) {
            trans_sim_nodal_omp_windowed(mObj);
            return;
        }
        if (SymbolicRed_ && NumericRed_) {
            trans_sim_nodal(mObj);
            return;
        }
    }
    if (parallel_ && usePartitions_ && windowSize_ >= 2 && partitions_.size() >= 2 && !hasJJThermalNoise_
        && !hasResistorThermalNoise_ && correctorIter_ == 0 && !saveStateFile_.has_value()) {
        trans_sim_omp_windowed(mObj);
        return;
    }
#endif
    // Ensure time axis is cleared and pre-allocated
    results.timeAxis.clear();
    results.timeAxis.reserve(static_cast<size_t>(numKeptSteps_));
    if (!mObj.relevantTraces.empty()) {
        for (const auto& i : mObj.relevantIndices) {
            if (eventsOnly_ && i >= 0 && i < static_cast<int64_t>(useEventTracker_.size()) && useEventTracker_[i]) {
                continue;
            }
            if (results.xVector[i]) { results.xVector[i]->reserve(static_cast<size_t>(numKeptSteps_)); }
        }
    } else {
        for (auto& v : results.xVector) {
            if (v) { v->reserve(static_cast<size_t>(numKeptSteps_)); }
        }
    }
    ProgressBar bar;
    if (!minOut_) {
        bar.set_bar_width(30);
        bar.fill_bar_progress_with("O");
        bar.fill_bar_remainder_with(" ");
        bar.set_status_text("Simulating");
        bar.set_total((float) simSize_);
        bar.create_thread();
    }
    const bool      hasRelevantTraces = !mObj.relevantTraces.empty();
    bool            stateSaved        = false;
    baseStepSize_                     = stepSize_;
    subSteps_                         = 1;
    subStepIdx_                       = 0;
    const bool      enableRollback    = (rollbackMode_ > 0 && !fixedStep_ && !jjs_.empty());
    constexpr int64_t CKPT_INTERVAL   = 128;
    constexpr int64_t MIN_RB_DIST     = 32;
    constexpr int64_t MAX_SUBSTEPS    = 16;
    int             ckptHead          = 0;
    int64_t         subStepEndIdx     = -1;
    int64_t         localRollbacks    = 0;
    int64_t         minSubSteps       = 1;
    int64_t         lastWinExitStep   = -1;
    int64_t         lastWinSubSteps   = 1;
    ckpt_[0].valid                    = false;
    ckpt_[1].valid                    = false;
    // Start the simulation loop
    for (int64_t i = 0; i < simSize_; ++i) {
        if (!minOut_ && (i & 63) == 0) { bar.update(static_cast<float>(i)); }

        if (subSteps_ > minSubSteps && i >= subStepEndIdx) {
            bool stillSwitching = false;
            if (subStepEndIdx < simSize_) {
                const double thresh = (0.125 * 2.0 * Constants::PI) / static_cast<double>(subSteps_);
                for (const auto& jj : jjs_) {
                    if (std::abs(jj.phi0_ - jj.pn2_) > thresh) {
                        stillSwitching = true;
                        break;
                    }
                }
            }
            if (stillSwitching) {
                subStepEndIdx = std::min(simSize_, i + 64);
            } else {
                const double oldH = stepSize_;
                const double minH = baseStepSize_ / static_cast<double>(minSubSteps);
                lastWinExitStep   = i;
                lastWinSubSteps   = subSteps_;
                subSteps_         = minSubSteps;
                subStepIdx_       = 0;
                rescale_mna_timestep(mObj, oldH, minH, i > 0);
                if (enableRollback) {
                    if (!(ckpt_[0].valid && ckpt_[0].stepIdx == i) && !(ckpt_[1].valid && ckpt_[1].stepIdx == i)) {
                        save_mna_checkpoint(ckpt_[ckptHead], i);
                        ckptHead ^= 1;
                    }
                }
            }
        }
        if (enableRollback && (i % CKPT_INTERVAL == 0)) {
            if (!(ckpt_[0].valid && ckpt_[0].stepIdx == i) && !(ckpt_[1].valid && ckpt_[1].stepIdx == i)) {
                save_mna_checkpoint(ckpt_[ckptHead], i);
                ckptHead ^= 1;
            }
        }

        double        step     = static_cast<double>(i) * baseStepSize_;
        // With capacitor IC= the state at t = 0 is the solved initial state (no step is taken there).
        const int64_t subStart = (i == 0) ? (capacitorIC_ ? subSteps_ : subSteps_ - 1) : 0;
        for (int64_t sub = subStart; sub < subSteps_; ++sub) {
            subStepIdx_ = (i == 0) ? 0 : sub;
            step        = (subSteps_ == 1 || i == 0)
                                  ? (static_cast<double>(i) * baseStepSize_)
                                  : ((static_cast<double>(i - 1)
                                      + static_cast<double>(sub + 1) / static_cast<double>(subSteps_))
                                     * baseStepSize_);
            // Setup the b matrix
            setup_b(mObj, i, step);
            if (needsTR_) { break; }
            // Solve Ax=b, storing the results in x_
            solve_step(mObj);
            if (needsTR_) { break; }
        }
        subStepIdx_ = 0;

        if (needsTR_) {
            if (enableRollback && subSteps_ < MAX_SUBSTEPS) {
                int     rbSlot   = -1;
                int64_t bestStep = -1;
                for (int s = 0; s < 2; ++s) {
                    if (ckpt_[s].valid && ckpt_[s].stepIdx <= i
                        && (i - ckpt_[s].stepIdx >= MIN_RB_DIST || ckpt_[s].stepIdx == 0)) {
                        if (ckpt_[s].stepIdx > bestStep) {
                            bestStep = ckpt_[s].stepIdx;
                            rbSlot   = s;
                        }
                    }
                }
                if (rbSlot < 0) {
                    for (int s = 0; s < 2; ++s) {
                        if (ckpt_[s].valid && ckpt_[s].stepIdx <= i && ckpt_[s].stepIdx > bestStep) {
                            bestStep = ckpt_[s].stepIdx;
                            rbSlot   = s;
                        }
                    }
                }
                if (rbSlot >= 0) {
                    const int64_t failingSubSteps = subSteps_;
                    const double  oldH            = stepSize_;
                    const bool    winExitReTrig   = (failingSubSteps == minSubSteps && lastWinExitStep >= 0
                                                     && (i - lastWinExitStep) <= 64);
                    if (winExitReTrig) {
                        minSubSteps = std::max(minSubSteps * 2, lastWinSubSteps);
                    }
                    const int64_t newSubSteps
                            = winExitReTrig ? minSubSteps : std::max(ckpt_[rbSlot].subSteps * 2, failingSubSteps * 2);
                    const double  newH = baseStepSize_ / static_cast<double>(newSubSteps);
                    ++localRollbacks;
                    ++stepHalvings_;
                    if (verb_ >= 1 || warnStep_) {
                        std::cout << "JoSIM: Local rollback #" << localRollbacks << " at step " << i << " -> "
                                  << ckpt_[rbSlot].stepIdx << " triggered by "
                                  << (offendingJJ_.empty() ? "JJ" : offendingJJ_) << " (sub-steps " << failingSubSteps
                                  << " -> " << newSubSteps << ", h = " << oldH << " -> " << newH << ")\n";
                    }
                    needsTR_ = false;
                    restore_mna_checkpoint(mObj, ckpt_[rbSlot]);
                    const int64_t rbStep     = ckpt_[rbSlot].stepIdx;
                    const double  rbTimeCut  = (static_cast<double>(rbStep) - 0.5) * baseStepSize_;
                    const size_t  newKeptLen = static_cast<size_t>(
                            std::lower_bound(results.timeAxis.begin(), results.timeAxis.end(), rbTimeCut)
                            - results.timeAxis.begin());
                    results.timeAxis.resize(newKeptLen);
                    if (hasRelevantTraces) {
                        for (const auto& j : mObj.relevantIndices) {
                            if (results.xVector[j] && results.xVector[j]->size() > newKeptLen) {
                                results.xVector[j]->resize(newKeptLen);
                            }
                        }
                    } else {
                        for (auto& vecOpt : results.xVector) {
                            if (vecOpt && vecOpt->size() > newKeptLen) { vecOpt->resize(newKeptLen); }
                        }
                    }
                    for (auto& vecOpt : results.sourceCurrents) {
                        if (vecOpt && vecOpt->size() > newKeptLen) { vecOpt->resize(newKeptLen); }
                    }
                    subSteps_     = newSubSteps;
                    subStepEndIdx = (rollbackMode_ >= 2 || localRollbacks > 8)
                                            ? simSize_
                                            : std::max(subStepEndIdx, std::min(simSize_, i + 128));
                    rescale_mna_timestep(mObj, ckpt_[rbSlot].stepSize, newH, rbStep > 0);
                    i = rbStep - 1;
                    continue;
                }
            }
            stepSize_   = baseStepSize_;
            subSteps_   = 1;
            subStepIdx_ = 0;
            if (!minOut_) {
                bar.complete();
                std::cout << "\n";
            }
            return;
        }

        // Store results (only requested, and only kept steps when decimation is active)
        const double baseTime = static_cast<double>(i) * baseStepSize_;
        if (!useDecimation_ || keepStep_[i] != 0) {
            const int32_t kSlot = static_cast<int32_t>(results.timeAxis.size());
            results.timeAxis.emplace_back(baseTime);
            if (hasRelevantTraces) {
                for (const auto& j : mObj.relevantIndices) {
                    if (eventsOnly_ && j >= 0 && j < static_cast<int64_t>(useEventTracker_.size())
                        && useEventTracker_[j]) {
                        record_inloop_event(j, kSlot, x_[j]);
                    } else if (results.xVector[j]) {
                        results.xVector[j]->emplace_back(x_[j]);
                    }
                }
            } else {
                for (size_t j = 0; j < results.xVector.size(); ++j) {
                    if (results.xVector[j]) { results.xVector[j]->emplace_back(x_[j]); }
                }
            }
            if (hasRelevantTraces) {
                for (const auto& j : mObj.relevantIndices) {
                    if (!std::isfinite(x_[j])) {
                        Errors::simulation_errors(SimulationErrors::SOLVER_FAILURE,
                                                  "Non-finite solution; model or numerical range exceeded");
                    }
                }
            }
            // Requested current sources report the samples they applied (upstream 30e311b).
            for (size_t k = 0; k < results.sourceCurrents.size(); ++k) {
                if (results.sourceCurrents[k]) { results.sourceCurrents[k]->push_back(lastSrcVal_[k]); }
            }
        }
        if (!stateSaved && saveStateFile_.has_value() && saveStateFile_->second.has_value()
            && baseTime >= saveStateFile_->second.value()) {
            save_state(saveStateFile_->first, mObj, i);
            stateSaved = true;
        }
    }
    stepSize_   = baseStepSize_;
    subSteps_   = 1;
    subStepIdx_ = 0;
    if (!stateSaved && saveStateFile_.has_value()) {
        save_state(saveStateFile_->first, mObj, simSize_ - 1);
        stateSaved = true;
    }

    // Sync device states back to mObj.components.devices for callers that reuse mObj (e.g. IV)
    for (size_t idx = 0; idx < mObj.components.junctionIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.junctionIndices[idx]] = jjs_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.resistorIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.resistorIndices[idx]] = resistors_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.inductorIndices.size(); ++idx) {
        auto& dst = std::get<Inductor>(mObj.components.devices[mObj.components.inductorIndices[idx]]);
        dst.In2_  = inductors_[idx].In2_;
        dst.In3_  = inductors_[idx].In3_;
        dst.In4_  = inductors_[idx].In4_;
    }
    for (size_t idx = 0; idx < mObj.components.capacitorIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.capacitorIndices[idx]] = capacitors_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.txIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.txIndices[idx]] = txlines_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.vsIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.vsIndices[idx]] = vsources_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.psIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.psIndices[idx]] = psources_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.ccvsIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.ccvsIndices[idx]] = ccvss_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.vccsIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.vccsIndices[idx]] = vccss_[idx];
    }
    for (size_t idx = 0; idx < mObj.components.nanowireIndices.size(); ++idx) {
        mObj.components.devices[mObj.components.nanowireIndices[idx]] = nanowires_[idx];
    }

    if (!minOut_) {
        bar.complete();
        std::cout << "\n";
    }
}

void Simulation::solve_step(Matrix& mObj) {
    solve_lu(mObj);
    if (correctorIter_ > 0 && !jjs_.empty()) { corrector_jj(mObj); }
    if (!nonlinearInductors_.empty()) { solve_nonlinear(mObj); }
}

void Simulation::linearize_inductor(Matrix& mObj, size_t j, double current) {
    auto& temp = inductors_[nonlinearInductors_[j]];
    if (temp.linearize(current, stepSize_)) {
        mObj.nz[nonlinearNz_[j]] = temp.matrixInfo.nonZeros_[temp.self_index()];
        needsLU_                 = true;
    }
}

// Newton iterations on the nonlinear inductor rows (upstream 3.1's solve_step): setup_b sampled the sources and
// shifted the histories once; only the nonlinear rows and the trial solution change here. A failure asks for a
// shorter step (needsTR_), which the loop answers with a rollback, or else a global step reduction.
bool Simulation::solve_nonlinear(Matrix& mObj) {
    const auto failed = [&](const std::string& message) {
        nonlinearFailure_ = message;
        needsTR_          = true;
        return false;
    };
    const double scale    = atyp_ == AnalysisType::Voltage ? 1.5 / stepSize_ : 1.0 / Constants::SIGMA;
    const auto   evaluate = [&](const std::vector<double>& values, std::vector<double>& residuals,
                              std::vector<double>* tolerances) {
        residuals.clear();
        if (tolerances) { tolerances->clear(); }
        for (auto k : nonlinearInductors_) {
            const auto&  device     = inductors_[k];
            const double current    = values[*device.indexInfo.currentIndex_];
            const double self       = device.flux(current);
            const double inductance = device.differential_inductance(current);
            double node = ((device.indexInfo.posIndex_ ? values[*device.indexInfo.posIndex_] : 0.0)
                           - (device.indexInfo.negIndex_ ? values[*device.indexInfo.negIndex_] : 0.0));
            if (atyp_ == AnalysisType::Phase) { node -= device.phiOffset_; }
            node /= scale;
            double mutualFlux = 0.0, magnitude = std::abs(node) + std::abs(self) + std::abs(device.fluxHistory_);
            for (const auto& mutual : device.get_mutualInductance()) {
                const double flux = mutual.second * values[*inductors_[mutual.first].indexInfo.currentIndex_];
                mutualFlux += flux;
                magnitude  += std::abs(flux);
            }
            const double residual = node - self - mutualFlux - device.fluxHistory_;
            if (!std::isfinite(residual) || !std::isfinite(magnitude) || !std::isfinite(scale * inductance)) {
                return false;
            }
            residuals.push_back(residual);
            if (tolerances) { tolerances->push_back(1e-26 + 1e-12 * magnitude); }
        }
        return true;
    };
    const auto norm = [](const std::vector<double>& residuals, const std::vector<double>& tolerances) {
        double maximum = 0.0;
        for (size_t i = 0; i < residuals.size(); ++i) {
            maximum = std::max(maximum, std::abs(residuals[i]) / tolerances[i]);
        }
        return maximum;
    };
    if (!std::all_of(x_.begin(), x_.end(), [](double v) { return std::isfinite(v); })) {
        return failed("non-finite nonlinear flux or differential inductance");
    }
    std::vector<double> trial = x_, next(x_.size()), residuals, tolerances, nextResiduals;
    for (int iteration = 0; iteration <= 40; ++iteration) {
        if (!evaluate(trial, residuals, &tolerances)) {
            return failed("non-finite nonlinear flux or differential inductance");
        }
        const double previous = norm(residuals, tolerances);
        if (previous <= 1.0) {
            x_ = std::move(trial);
            return true;
        }
        if (iteration == 40) { return failed("nonlinear inductor Newton iteration limit reached"); }
        for (size_t j = 0; j < nonlinearInductors_.size(); ++j) {
            auto&         device  = inductors_[nonlinearInductors_[j]];
            const int64_t row     = *device.indexInfo.currentIndex_;
            const double  current = trial[row];
            b_[row] = scale * (device.fluxHistory_ + device.flux(current) - device.differential_inductance(current) * current);
            if (atyp_ == AnalysisType::Phase) { b_[row] += device.phiOffset_; }
            if (!std::isfinite(b_[row])) { return failed("non-finite nonlinear inductor linearization"); }
            linearize_inductor(mObj, j, current);
        }
        if (needsLU_) {
            refactor_lu(mObj);
            needsLU_ = false;
        }
        solve_lu(mObj); // candidate in x_
        bool   accepted = false;
        double damping  = 1.0;
        for (int backtrack = 0; backtrack <= 16; ++backtrack, damping *= 0.5) {
            for (size_t i = 0; i < next.size(); ++i) { next[i] = (1.0 - damping) * trial[i] + damping * x_[i]; }
            if (!std::all_of(next.begin(), next.end(), [](double v) { return std::isfinite(v); })) { continue; }
            if (evaluate(next, nextResiduals, nullptr)) {
                const double nextNorm = norm(nextResiduals, tolerances);
                if (nextNorm <= 1.0 || nextNorm < previous * (1.0 - 1e-4 * damping)) {
                    trial.swap(next);
                    accepted = true;
                    break;
                }
            }
        }
        if (!accepted) { return failed("nonlinear inductor Newton damping did not reduce the flux residual"); }
    }
    return failed("nonlinear inductor solve did not converge");
}

// initialize_capacitors() solves the initial state on the matrix's device objects; the loop's device arrays take
// the histories it wrote.
void Simulation::sync_initial_state(Matrix& mObj) {
    const auto& c = mObj.components;
    for (size_t k = 0; k < c.capacitorIndices.size(); ++k) {
        const auto& d     = std::get<Capacitor>(c.devices[c.capacitorIndices[k]]);
        capacitors_[k].pn2_ = d.pn2_;
        capacitors_[k].pn3_ = d.pn3_;
        capacitors_[k].pn4_ = d.pn4_;
    }
    for (size_t k = 0; k < c.inductorIndices.size(); ++k) {
        const auto& d              = std::get<Inductor>(c.devices[c.inductorIndices[k]]);
        inductors_[k].In2_          = d.In2_;
        inductors_[k].previousFlux_ = d.previousFlux_;
    }
    for (size_t k = 0; k < c.junctionIndices.size(); ++k) {
        const auto& d = std::get<JJ>(c.devices[c.junctionIndices[k]]);
        auto&       j = jjs_[k];
        j.pn2_        = d.pn2_;
        j.pn3_        = d.pn3_;
        j.vn2_        = d.vn2_;
        j.vn3_        = d.vn3_;
        j.gatePn1_    = d.gatePn1_;
        j.gatePn2_    = d.gatePn2_;
        if (j.state_ != d.state_) {
            j.state_                      = d.state_;
            j.matrixInfo.nonZeros_.back() = d.matrixInfo.nonZeros_.back();
            mObj.nz[j.nzBackIndex_]        = j.matrixInfo.nonZeros_.back();
        }
    }
    for (size_t k = 0; k < c.resistorIndices.size(); ++k) {
        resistors_[k].pn2_ = std::get<Resistor>(c.devices[c.resistorIndices[k]]).pn2_;
    }
    for (size_t k = 0; k < c.vsIndices.size(); ++k) {
        vsources_[k].pn2_ = std::get<VoltageSource>(c.devices[c.vsIndices[k]]).pn2_;
    }
    for (size_t k = 0; k < c.psIndices.size(); ++k) {
        const auto& d     = std::get<PhaseSource>(c.devices[c.psIndices[k]]);
        psources_[k].pn1_ = d.pn1_;
        psources_[k].pn2_ = d.pn2_;
    }
    for (size_t k = 0; k < c.ccvsIndices.size(); ++k) {
        ccvss_[k].pn2_ = std::get<CCVS>(c.devices[c.ccvsIndices[k]]).pn2_;
    }
    for (size_t k = 0; k < c.vccsIndices.size(); ++k) {
        vccss_[k].pn2_ = std::get<VCCS>(c.devices[c.vccsIndices[k]]).pn2_;
    }
    for (size_t k = 0; k < c.txIndices.size(); ++k) {
        const auto& d    = std::get<TransmissionLine>(c.devices[c.txIndices[k]]);
        txlines_[k].n1_1_ = d.n1_1_;
        txlines_[k].n1_2_ = d.n1_2_;
    }
}

void Simulation::reduce_step(Input& iObj, Matrix& mObj) {
    if (fixedStep_) {
        Errors::simulation_errors(SimulationErrors::PHASEGUESS_TOO_LARGE,
                                  offendingJJ_.empty() ? "unknown" : offendingJJ_);
    }
    const double oldStep = iObj.transSim.tstep();
    const double newStep = oldStep / 2.0;
    ++stepHalvings_;
    if (verb_ >= 1 || warnStep_) {
        std::cout << "JoSIM: Step halving #" << stepHalvings_ << " triggered by "
                  << (offendingJJ_.empty() ? "JJ" : offendingJJ_) << " (tstep " << oldStep << " -> " << newStep
                  << ")\n";
    }
    iObj.transSim.tstep(newStep);
    Rng::rewind();
    bool tempMinOut = iObj.argMin;
    if (!iObj.argMin) { iObj.argMin = true; }
    Matrix newmObj;
    mObj = newmObj;
    // Create the matrix in csr format
    for (auto& i : mObj.sourcegen) { i.clearMisc(); }
    mObj.create_matrix(iObj);
    find_relevant_traces(iObj, mObj);
    //// Dump expanded Netlist since it is no longer needed
    // iObj.netlist.expNetlist.clear();
    // iObj.netlist.expNetlist.shrink_to_fit();
    if (!tempMinOut) { iObj.argMin = tempMinOut; }
    results.xVector.clear();
    results.sourceCurrents.clear();
    results.phaseBefore.clear();
    results.timeAxis.clear();
}

void Simulation::setup_b(Matrix& mObj, int64_t i, double step, double factor) {
#ifdef _OPENMP
    const int64_t nJJ  = static_cast<int64_t>(jjs_.size());
    const int64_t nRes = (atyp_ == AnalysisType::Phase) ? static_cast<int64_t>(resistors_.size()) : 0;
    const int64_t nInd = (atyp_ == AnalysisType::Voltage) ? static_cast<int64_t>(inductors_.size()) : 0;
    const int64_t nCap = static_cast<int64_t>(capacitors_.size());
    if (parallel_ && !hasJJThermalNoise_ && !hasResistorThermalNoise_ && nanowires_.empty() && factor == 1.0
        && !jjScaled_ && nonlinearInductors_.empty() && (nJJ + nRes + nInd * 4 + nCap >= 32768)) {
        const int64_t bSize        = static_cast<int64_t>(b_.size());
        const bool    checkPhase   = (static_cast<double>(i) / static_cast<double>(simSize_) > 0.01);
        bool          localNeedsTR = false;
        bool          localNeedsLU = false;
        const int     nThreads     = std::min<int>(8, omp_get_max_threads());

#pragma omp parallel num_threads(nThreads) reduction(|| : localNeedsTR, localNeedsLU)
        {
#pragma omp for schedule(static)
            for (int64_t r = 0; r < bSize; ++r) { b_[r] = 0.0; }

#pragma omp for schedule(static) nowait
            for (int64_t idx = 0; idx < nJJ; ++idx) {
                if (localNeedsTR) { continue; }
                auto&       temp  = jjs_[idx];
                const auto& model = temp.model_;
                if (temp.indexInfo.posIndex_ && !temp.indexInfo.negIndex_) {
                    temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
                } else if (!temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                    temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
                } else if (temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                    temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
                } else {
                    temp.pn1_ = 0.0;
                }
                if (i > 0 || subStepIdx_ > 0) {
                    if (atyp_ == AnalysisType::Voltage) {
                        temp.vn1_ = temp.pn1_;
                        temp.pn1_ = x_[temp.variableIndex_];
                    } else if (atyp_ == AnalysisType::Phase) {
                        temp.vn1_ = x_[temp.variableIndex_];
                    }
                }
                double v0        = temp.vn1_ + 1.5 * (temp.vn1_ - temp.vn2_) - 0.5 * (temp.vn2_ - temp.vn3_);
                const double pH  = temp.pn1_ + (1.0 / 3.0) * (temp.pn1_ - temp.pn2_);
                temp.phi0_       = pH + ((1.0 / Constants::SIGMA) * ((2.0 * stepSize_) / 3.0)) * v0;
                if (checkPhase && std::abs(temp.phi0_ - temp.pn1_) > (0.20 * 2 * Constants::PI)) {
                    localNeedsTR = true;
                    continue;
                }
                if (atyp_ == AnalysisType::Voltage) {
                    b_[temp.variableIndex_] = Constants::SIGMA
                                              * (-(2.0 / stepSize_) * temp.pn1_ + (1.0 / (2.0 * stepSize_)) * temp.pn2_);
                } else if (atyp_ == AnalysisType::Phase) {
                    b_[temp.variableIndex_] = pH;
                }
                temp.pn4_ = temp.pn3_;
                temp.pn3_ = temp.pn2_;
                temp.pn2_ = temp.pn1_;
                temp.vn6_ = temp.vn5_;
                temp.vn5_ = temp.vn4_;
                temp.vn4_ = temp.vn3_;
                temp.vn3_ = temp.vn2_;
                if (model.rtype() == 1) {
                    if (temp.update_value(v0)) {
                        const double newNz         = temp.matrixInfo.nonZeros_.back();
                        mObj.nz[temp.nzBackIndex_] = newNz;
#ifndef SLU
                        if (usePartitions_) {
                            const int64_t p                      = jjPartIdx_[idx];
                            partitions_[p].nz[jjPartNzIdx_[idx]] = newNz;
                            partitions_[p].needsLU               = true;
                        }
#endif
                        localNeedsLU = true;
                    }
                }
                const auto&  cpr        = model.cpr();
                const double phiOff     = model.phiOff();
                const double ic         = model.ic();
                double       ic_sin_phi = 0.0;
                if (cpr.size() == 1) {
                    ic_sin_phi += ic * (cpr[0] * sin(1 * (temp.phi0_ - phiOff)));
                } else {
                    for (int harm = 0; harm < static_cast<int>(cpr.size()); ++harm) {
                        ic_sin_phi += ic * (cpr[harm] * sin((harm + 1) * (temp.phi0_ - phiOff)));
                    }
                }
                temp.cTerm_ = -(((2 * model.c()) / stepSize_) * temp.vn1_) + ((model.c() / (2.0 * stepSize_)) * temp.vn2_);
                if (model.tDep()) {
                    ic_sin_phi = JJ::tdep_supercurrent(cpr.data(), static_cast<int>(cpr.size()), temp.phi0_, phiOff, model.d(), model.t(), temp.del_, model.rn());
                }
                b_[temp.indexInfo.currentIndex_.value()]
                        = temp.matrixInfo.nonZeros_.back()
                          * (ic_sin_phi - (((2 * model.c()) / stepSize_) * temp.vn1_)
                             + ((model.c() / (2.0 * stepSize_)) * temp.vn2_) + temp.it_);
                temp.vn2_ = temp.vn1_;
            }

            if (nRes > 0) {
#pragma omp for schedule(static) nowait
                for (int64_t idx = 0; idx < nRes; ++idx) {
                    auto&       temp = resistors_[idx];
                    NodeConfig& nc   = temp.indexInfo.nodeConfig_;
                    if (nc == NodeConfig::POSGND) {
                        temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
                    } else if (nc == NodeConfig::GNDNEG) {
                        temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
                    } else if (nc == NodeConfig::POSNEG) {
                        temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
                    } else {
                        temp.pn1_ = 0.0;
                    }
                    b_[temp.indexInfo.currentIndex_.value()] = temp.pn1_ + (1.0 / 3.0) * (temp.pn1_ - temp.pn2_);
                    temp.pn4_                                = temp.pn3_;
                    temp.pn3_                                = temp.pn2_;
                    temp.pn2_                                = temp.pn1_;
                }
            }

            if (nCap > 0) {
#pragma omp for schedule(static) nowait
                for (int64_t idx = 0; idx < nCap; ++idx) {
                    auto& temp = capacitors_[idx];
                    if (temp.indexInfo.posIndex_ && !temp.indexInfo.negIndex_) {
                        temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
                    } else if (!temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                        temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
                    } else if (temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                        temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
                    } else {
                        temp.pn1_ = 0.0;
                    }
                    if (atyp_ == AnalysisType::Voltage) {
                        b_[temp.indexInfo.currentIndex_.value()] = temp.pn1_ + (1.0 / 3.0) * (temp.pn1_ - temp.pn2_);
                    } else if (atyp_ == AnalysisType::Phase) {
                        b_[temp.indexInfo.currentIndex_.value()]
                                = temp.pn1_
                                  + ((5.0 / 3.0) * (temp.pn1_ - temp.pn2_) - (7.0 / 9.0) * (temp.pn2_ - temp.pn3_)
                                     + (1.0 / 9.0) * (temp.pn3_ - temp.pn4_));
                        temp.pn7_ = temp.pn6_;
                        temp.pn6_ = temp.pn5_;
                        temp.pn5_ = temp.pn4_;
                        temp.pn4_ = temp.pn3_;
                        temp.pn3_ = temp.pn2_;
                    }
                    temp.pn2_ = temp.pn1_;
                }
            }

            if (nInd > 0) {
                const double h = stepSize_;
#pragma omp for schedule(static)
                for (int64_t idx = 0; idx < nInd; ++idx) {
                    auto&         temp   = inductors_[idx];
                    const int64_t curIdx = temp.indexInfo.currentIndex_.value();
                    double        bVal   = -(2.0 * temp.netlistInfo.value_ / h) * x_[curIdx]
                                  + ((temp.netlistInfo.value_ / (2.0 * h)) * temp.In2_);
                    for (const auto& m : temp.get_mutualInductance()) {
                        const Inductor& mi   = inductors_[m.first];
                        const int64_t   mCur = mi.indexInfo.currentIndex_.value();
                        bVal                += (-((2.0 * m.second) / h) * x_[mCur] + (m.second / (2.0 * h)) * mi.In2_);
                    }
                    b_[curIdx] = bVal;
                }
#pragma omp for schedule(static) nowait
                for (int64_t idx = 0; idx < nInd; ++idx) {
                    auto& temp = inductors_[idx];
                    temp.In4_  = temp.In3_;
                    temp.In3_  = temp.In2_;
                    temp.In2_  = x_[temp.indexInfo.currentIndex_.value()];
                }
            }
        }

        if (localNeedsTR) {
            needsTR_ = true;
            return;
        }
        if (localNeedsLU) {
            refactor_lu(mObj);
            needsLU_ = false;
        }
        handle_cs(mObj, step, i);
        handle_vs(mObj, i, step, factor);
        handle_ps(mObj, i, step, factor);
        handle_ccvs(mObj);
        handle_vccs(mObj);
        handle_tx(mObj, i, step);
        return;
    }
#endif
    // Reset b vector in place without deallocating capacity
    std::fill(b_.begin(), b_.end(), 0.0);
    // Handle jj
    handle_jj(mObj, i, step, factor);
    if (needsTR_) { return; }
    // Handle superconducting nanowires / cryotrons
    handle_nanowires(mObj, i, step, factor);
    // Handle current sources
    handle_cs(mObj, step, i);
    // Handle resistors
    handle_resistors(mObj, step);
    // Handle inductors
    handle_inductors(mObj, factor);
    if (needsTR_) { return; }
    // Re-factorize the LU if any jj, nanowire or nonlinear inductor changed its matrix entry
    if (needsLU_) {
        refactor_lu(mObj);
        needsLU_ = false;
    }
    // Handle capacitors
    handle_capacitors(mObj);
    // Handle voltage sources
    handle_vs(mObj, i, step, factor);
    // Handle phase sources
    handle_ps(mObj, i, step, factor);
    // Handle ccvs
    handle_ccvs(mObj);
    // Handle vccs
    handle_vccs(mObj);
    // Handle transmission lines
    handle_tx(mObj, i, step);
}

void Simulation::handle_cs(Matrix& mObj, double& step, const int64_t& i) {
    (void) i;
    const auto&  csList = mObj.components.currentsources;
    const size_t nCS    = csList.size();
    const bool   dedup  = (mcRuns_ <= 1 && csSameAsPrev_.size() == nCS);
    double       srcVal = 0.0;
    for (size_t k = 0; k < nCS; ++k) {
        const auto& j = csList[k];
        if (!dedup || !csSameAsPrev_[k]) {
            srcVal = mObj.sourcegen[j.sourceIndex_].value(step);
        }
        if (!lastSrcVal_.empty()) { lastSrcVal_[j.sourceIndex_] = srcVal; }
        if (j.indexInfo.nodeConfig_ == NodeConfig::POSGND) {
            b_[j.indexInfo.posIndex_.value()] -= srcVal;
        } else if (j.indexInfo.nodeConfig_ == NodeConfig::GNDNEG) {
            b_[j.indexInfo.negIndex_.value()] += srcVal;
        } else if (j.indexInfo.nodeConfig_ == NodeConfig::POSNEG) {
            b_[j.indexInfo.posIndex_.value()] -= srcVal;
            b_[j.indexInfo.negIndex_.value()] += srcVal;
        }
    }
}

void Simulation::handle_resistors(Matrix& mObj, double& step) {
    if (resistors_.empty()) { return; }
    if (!hasResistorThermalNoise_) {
        if (atyp_ != AnalysisType::Phase) { return; }
        const int64_t nRes = static_cast<int64_t>(resistors_.size());
#ifdef _OPENMP
        if (parallel_ && nRes >= 8192) {
            const int nThreads = std::min<int>(8, std::min<int>(omp_get_max_threads(), static_cast<int>(nRes / 4096)));
#pragma omp parallel for schedule(static) num_threads(nThreads)
            for (int64_t idx = 0; idx < nRes; ++idx) {
                auto&       temp = resistors_[idx];
                NodeConfig& nc   = temp.indexInfo.nodeConfig_;
                if (nc == NodeConfig::POSGND) {
                    temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
                } else if (nc == NodeConfig::GNDNEG) {
                    temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
                } else if (nc == NodeConfig::POSNEG) {
                    temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
                } else {
                    temp.pn1_ = 0.0;
                }
                b_[temp.indexInfo.currentIndex_.value()] = temp.pn1_ + (1.0 / 3.0) * (temp.pn1_ - temp.pn2_);
                temp.pn4_                                = temp.pn3_;
                temp.pn3_                                = temp.pn2_;
                temp.pn2_                                = temp.pn1_;
            }
            return;
        }
#endif
        for (int64_t idx = 0; idx < nRes; ++idx) {
            auto&       temp = resistors_[idx];
            NodeConfig& nc   = temp.indexInfo.nodeConfig_;
            if (nc == NodeConfig::POSGND) {
                temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
            } else if (nc == NodeConfig::GNDNEG) {
                temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
            } else if (nc == NodeConfig::POSNEG) {
                temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
            } else {
                temp.pn1_ = 0.0;
            }
            // 4/3 φp1 - 1/3 φp2
            b_[temp.indexInfo.currentIndex_.value()] = temp.pn1_ + (1.0 / 3.0) * (temp.pn1_ - temp.pn2_);
            temp.pn4_                                = temp.pn3_;
            temp.pn3_                                = temp.pn2_;
            temp.pn2_                                = temp.pn1_;
        }
        return;
    }

    for (auto& temp : resistors_) {
        const double noiseVal = temp.thermalNoise ? temp.thermalNoise.value().value(step) : 0.0;
        NodeConfig&  nc       = temp.indexInfo.nodeConfig_;
        if (nc == NodeConfig::POSGND) {
            b_[temp.indexInfo.posIndex_.value()] -= noiseVal;
            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
        } else if (nc == NodeConfig::GNDNEG) {
            b_[temp.indexInfo.negIndex_.value()] += noiseVal;
            temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
        } else if (nc == NodeConfig::POSNEG) {
            b_[temp.indexInfo.posIndex_.value()] -= noiseVal;
            b_[temp.indexInfo.negIndex_.value()] += noiseVal;
            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
        } else {
            temp.pn1_ = 0.0;
        }
        if (atyp_ == AnalysisType::Phase) {
            // 4/3 φp1 - 1/3 φp2
            b_[temp.indexInfo.currentIndex_.value()] = temp.pn1_ + (1.0 / 3.0) * (temp.pn1_ - temp.pn2_);
            temp.pn4_                                = temp.pn3_;
            temp.pn3_                                = temp.pn2_;
            temp.pn2_                                = temp.pn1_;
        }
    }
}

void Simulation::handle_inductors(Matrix& mObj, double factor) {
    if (atyp_ != AnalysisType::Voltage) {
        if (hasIndFluxOffset_) {
            for (const auto& temp : inductors_) {
                if (temp.phiOffset_ != 0.0) {
                    b_[temp.indexInfo.currentIndex_.value()] = temp.phiOffset_;
                }
            }
        }
        // Nonlinear branch: sigma dphi = Phi(I) + sum M Im, linearized at the present current (upstream 3.1).
        for (size_t j = 0; j < nonlinearInductors_.size(); ++j) {
            auto&         temp    = inductors_[nonlinearInductors_[j]];
            const int64_t row     = temp.indexInfo.currentIndex_.value();
            const double  current = x_[row];
            const double  rhs     = (temp.flux(current) - temp.differential_inductance(current) * current)
                                   / Constants::SIGMA;
            if (!std::isfinite(rhs)) {
                nonlinearFailure_ = temp.netlistInfo.label_ + ": flux or differential inductance exceeds the numerical range";
                needsTR_          = true;
                return;
            }
            temp.fluxHistory_ = 0.0;
            b_[row]           = temp.phiOffset_ + rhs;
            linearize_inductor(mObj, j, current);
        }
        return;
    }
    const double h = stepSize_ * factor;
    for (auto& temp : inductors_) {
        const int64_t curIdx = temp.indexInfo.currentIndex_.value();
        // -2L/h Ip + L/2h Ip2
        b_[curIdx]           = -(2.0 * temp.netlistInfo.value_ / h) * x_[curIdx]
                     + ((temp.netlistInfo.value_ / (2.0 * h)) * temp.In2_);
        // -2M/h Im + M/2h Im2
        for (const auto& m : temp.get_mutualInductance()) {
            Inductor& mi  = inductors_[m.first];
            b_[curIdx]   += (-((2 * m.second) / h) * x_[mi.indexInfo.currentIndex_.value()]
                           + (m.second / (2.0 * h)) * mi.In2_);
        }
    }
    // Nonlinear branch: BDF2 on the total flux, Phi(I) linearized at the present current (upstream 3.1).
    for (size_t j = 0; j < nonlinearInductors_.size(); ++j) {
        auto&         temp      = inductors_[nonlinearInductors_[j]];
        const int64_t row       = temp.indexInfo.currentIndex_.value();
        const double  current   = x_[row];
        const double  flux      = temp.flux(current);
        const double  slope     = temp.differential_inductance(current);
        double        totalFlux = flux;
        for (const auto& m : temp.get_mutualInductance()) {
            totalFlux += m.second * x_[inductors_[m.first].indexInfo.currentIndex_.value()];
        }
        temp.fluxHistory_  = -(4.0 / 3.0) * totalFlux + (1.0 / 3.0) * temp.previousFlux_;
        temp.previousFlux_ = totalFlux;
        const double scale = 1.5 / h;
        const double rhs   = scale * (temp.fluxHistory_ + flux - slope * current);
        if (!std::isfinite(rhs) || !std::isfinite(scale * slope)) {
            nonlinearFailure_ = temp.netlistInfo.label_ + ": flux or differential inductance exceeds the numerical range";
            needsTR_          = true;
            return;
        }
        b_[row] = rhs;
        linearize_inductor(mObj, j, current);
    }
    // Shift the current histories only after every branch has read them, so coupled branches all use the same
    // preceding samples (upstream 3.1; the shift used to happen inside the loop above).
    for (auto& temp : inductors_) {
        temp.In4_ = temp.In3_;
        temp.In3_ = temp.In2_;
        temp.In2_ = x_[temp.indexInfo.currentIndex_.value()];
    }
}

void Simulation::handle_capacitors(Matrix& mObj) {
    if (capacitors_.empty()) { return; }
    const int64_t nCap = static_cast<int64_t>(capacitors_.size());
#ifdef _OPENMP
    if (parallel_ && nCap >= 8192) {
        const int nThreads = std::min<int>(8, std::min<int>(omp_get_max_threads(), static_cast<int>(nCap / 4096)));
#pragma omp parallel for schedule(static) num_threads(nThreads)
        for (int64_t idx = 0; idx < nCap; ++idx) {
            auto& temp = capacitors_[idx];
            if (temp.indexInfo.posIndex_ && !temp.indexInfo.negIndex_) {
                temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
            } else if (!temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
            } else if (temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
            } else {
                temp.pn1_ = 0.0;
            }
            if (atyp_ == AnalysisType::Voltage) {
                b_[temp.indexInfo.currentIndex_.value()] = temp.pn1_ + (1.0 / 3.0) * (temp.pn1_ - temp.pn2_);
            } else if (atyp_ == AnalysisType::Phase) {
                b_[temp.indexInfo.currentIndex_.value()]
                        = temp.pn1_
                          + ((5.0 / 3.0) * (temp.pn1_ - temp.pn2_) - (7.0 / 9.0) * (temp.pn2_ - temp.pn3_)
                             + (1.0 / 9.0) * (temp.pn3_ - temp.pn4_));
                temp.pn7_ = temp.pn6_;
                temp.pn6_ = temp.pn5_;
                temp.pn5_ = temp.pn4_;
                temp.pn4_ = temp.pn3_;
                temp.pn3_ = temp.pn2_;
            }
            temp.pn2_ = temp.pn1_;
        }
        return;
    }
#endif
    for (int64_t idx = 0; idx < nCap; ++idx) {
        auto& temp = capacitors_[idx];
        if (temp.indexInfo.posIndex_ && !temp.indexInfo.negIndex_) {
            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
        } else if (!temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
            temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
        } else if (temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
        } else {
            temp.pn1_ = 0.0;
        }
        if (atyp_ == AnalysisType::Voltage) {
            // 4/3 Vp1 - 1/3 Vp2
            b_[temp.indexInfo.currentIndex_.value()] = temp.pn1_ + (1.0 / 3.0) * (temp.pn1_ - temp.pn2_);
        } else if (atyp_ == AnalysisType::Phase) {
            // (8/3)φn-1 - (22/9)φn-2 + (8/9)φn-3 - (1/9)φn-4
            b_[temp.indexInfo.currentIndex_.value()]
                    = temp.pn1_
                      + ((5.0 / 3.0) * (temp.pn1_ - temp.pn2_) - (7.0 / 9.0) * (temp.pn2_ - temp.pn3_)
                         + (1.0 / 9.0) * (temp.pn3_ - temp.pn4_));
            temp.pn7_ = temp.pn6_;
            temp.pn6_ = temp.pn5_;
            temp.pn5_ = temp.pn4_;
            temp.pn4_ = temp.pn3_;
            temp.pn3_ = temp.pn2_;
        }
        temp.pn2_ = temp.pn1_;
    }
}

void Simulation::handle_jj(Matrix& mObj, int64_t& i, double& step, double factor) {
    if (jjs_.empty()) { return; }
    const int64_t nJJ        = static_cast<int64_t>(jjs_.size());
    const bool    checkPhase = !cosimMode_ && ((double) i / (double) simSize_ > 0.01);

#ifdef _OPENMP
    if (parallel_ && !hasJJThermalNoise_ && !jjScaled_ && nJJ >= 8192) {
        const int nThreads     = std::min<int>(8, std::min<int>(omp_get_max_threads(), static_cast<int>(nJJ / 4096)));
        bool      localNeedsTR = false;
        bool      localNeedsLU = false;
#pragma omp parallel for schedule(static) num_threads(nThreads) reduction(|| : localNeedsTR, localNeedsLU)
        for (int64_t idx = 0; idx < nJJ; ++idx) {
            if (localNeedsTR) { continue; }
            auto&       temp  = jjs_[idx];
            const auto& model = temp.model_;
            if (temp.indexInfo.posIndex_ && !temp.indexInfo.negIndex_) {
                temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
            } else if (!temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
            } else if (temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
            } else {
                temp.pn1_ = 0.0;
            }
            if (atyp_ == AnalysisType::Voltage) {
                temp.vn1_ = temp.pn1_;
                temp.pn1_ = x_[temp.variableIndex_];
            } else if (atyp_ == AnalysisType::Phase) {
                temp.vn1_ = x_[temp.variableIndex_];
            }
            double v0  = temp.vn1_ + 1.5 * (temp.vn1_ - temp.vn2_) - 0.5 * (temp.vn2_ - temp.vn3_);
            temp.phi0_ = temp.pn1_ + ((1.0 / 3.0) * (temp.pn1_ - temp.pn2_)
                                      + ((1.0 / Constants::SIGMA) * ((2.0 * (stepSize_)) / 3.0)) * v0);
            if (checkPhase) {
                if (abs(temp.phi0_ - temp.pn1_) > (0.20 * 2 * Constants::PI)) {
                    localNeedsTR = true;
                    continue;
                }
            }
            if (atyp_ == AnalysisType::Voltage) {
                b_[temp.variableIndex_] = (Constants::SIGMA)
                                          * (-(2.0 / (stepSize_)) * temp.pn1_ + (1.0 / (2.0 * (stepSize_))) * temp.pn2_);
            } else if (atyp_ == AnalysisType::Phase) {
                b_[temp.variableIndex_] = temp.pn1_ + (1.0 / 3.0) * (temp.pn1_ - temp.pn2_);
            }
            temp.pn4_ = temp.pn3_;
            temp.pn3_ = temp.pn2_;
            temp.pn2_ = temp.pn1_;
            temp.vn6_ = temp.vn5_;
            temp.vn5_ = temp.vn4_;
            temp.vn4_ = temp.vn3_;
            temp.vn3_ = temp.vn2_;
            if (model.rtype() == 1) {
                auto testLU = temp.update_value(v0);
                if (testLU) {
                    const double newNz         = temp.matrixInfo.nonZeros_.back();
                    mObj.nz[temp.nzBackIndex_] = newNz;
#ifndef SLU
                    if (usePartitions_) {
                        const int64_t p                     = jjPartIdx_[idx];
                        partitions_[p].nz[jjPartNzIdx_[idx]] = newNz;
                        partitions_[p].needsLU              = true;
                    }
#endif
                    localNeedsLU = true;
                }
            }
            const auto&  cpr        = model.cpr();
            const double phiOff     = model.phiOff();
            const double ic         = model.ic();
            double       ic_sin_phi = 0.0;
            if (cpr.size() == 1) {
                ic_sin_phi += ic * (cpr[0] * sin(1 * (temp.phi0_ - phiOff)));
            } else {
                for (int harm = 0; harm < static_cast<int>(cpr.size()); ++harm) {
                    ic_sin_phi += ic * (cpr[harm] * sin((harm + 1) * (temp.phi0_ - phiOff)));
                }
            }
            temp.cTerm_ = -(((2 * model.c()) / (stepSize_)) * temp.vn1_)
                          + ((model.c() / (2.0 * (stepSize_))) * temp.vn2_);
            if (model.tDep()) {
                ic_sin_phi = JJ::tdep_supercurrent(cpr.data(), static_cast<int>(cpr.size()), temp.phi0_, phiOff, model.d(), model.t(), temp.del_, model.rn());
            }
            b_[temp.indexInfo.currentIndex_.value()]
                    = (temp.matrixInfo.nonZeros_.back())
                      * (ic_sin_phi - (((2 * model.c()) / (stepSize_)) * temp.vn1_)
                         + ((model.c() / (2.0 * (stepSize_))) * temp.vn2_) + temp.it_);
            temp.vn2_ = temp.vn1_;
        }
        if (localNeedsTR) {
            needsTR_ = true;
            return;
        }
        if (localNeedsLU) { needsLU_ = true; }
        return;
    }
#endif

    for (int64_t idx = 0; idx < nJJ; ++idx) {
        auto&       temp  = jjs_[idx];
        const auto& model = temp.model_;

        // ---- Node voltage/phase "pn1_" ----
        if (temp.indexInfo.posIndex_ && !temp.indexInfo.negIndex_) {
            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
        } else if (!temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
            temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
        } else if (temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
        } else {
            temp.pn1_ = 0.0;
        }
        // Use the previous solved phase/voltage during startup and at t = 0 as well as later (upstream 3.0);
        // a zero-state run starts with x_ = 0, so its first steps are unchanged.
        if (atyp_ == AnalysisType::Voltage) {
            temp.vn1_ = temp.pn1_;
            temp.pn1_ = x_[temp.variableIndex_];
        } else if (atyp_ == AnalysisType::Phase) {
            temp.vn1_ = x_[temp.variableIndex_];
        }
        // Guess voltage (V0)
        double v0  = temp.vn1_ + 1.5 * (temp.vn1_ - temp.vn2_) - 0.5 * (temp.vn2_ - temp.vn3_);
        // Phase guess (P0)
        temp.phi0_ = temp.pn1_ + ((1.0 / 3.0) * (temp.pn1_ - temp.pn2_)
                                  + ((1.0 / Constants::SIGMA) * ((2.0 * (stepSize_)) / 3.0)) * v0);
        // Ensure timestep is not too large
        if (checkPhase) {
            if (abs(temp.phi0_ - temp.pn1_) > (0.20 * 2 * Constants::PI)) {
                offendingJJ_ = temp.netlistInfo.label_;
                needsTR_     = true;
                return;
            }
        }

        // ---- RHS1 (phase/voltage equation row) ----
        if (atyp_ == AnalysisType::Voltage) {
            b_[temp.variableIndex_]
                    = (Constants::SIGMA) * (-(2.0 / (stepSize_)) * temp.pn1_ + (1.0 / (2.0 * (stepSize_))) * temp.pn2_);
        } else if (atyp_ == AnalysisType::Phase) {
            b_[temp.variableIndex_] = temp.pn1_ + (1.0 / 3.0) * (temp.pn1_ - temp.pn2_);
        }

        // ---- Shift history (phase + voltage) ----
        temp.pn4_ = temp.pn3_;
        temp.pn3_ = temp.pn2_;
        temp.pn2_ = temp.pn1_;

        temp.vn6_ = temp.vn5_;
        temp.vn5_ = temp.vn4_;
        temp.vn4_ = temp.vn3_;
        temp.vn3_ = temp.vn2_;

        // ---- Update junction transition (may trigger LU refactor) ----
        if (model.rtype() == 1) {
            auto testLU = temp.update_value(v0);
            if (testLU) {
                const double newNz         = temp.matrixInfo.nonZeros_.back();
                mObj.nz[temp.nzBackIndex_] = newNz;
#ifndef SLU
                if (usePartitions_) {
                    const int64_t p                      = jjPartIdx_[idx];
                    partitions_[p].nz[jjPartNzIdx_[idx]] = newNz;
                    partitions_[p].needsLU               = true;
                }
#endif
                if (!needsLU_) { needsLU_ = true; }
            }
        }
        // Thermal noise: one sample per step, with the amplitude of the conductance chosen for this step.
        if (temp.thermalNoise) {
            const double noise = temp.thermalNoise.value().value(step);
            if (temp.indexInfo.posIndex_) { b_[*temp.indexInfo.posIndex_] -= noise; }
            if (temp.indexInfo.negIndex_) { b_[*temp.indexInfo.negIndex_] += noise; }
        }
        // Ic * sin (phi * (φ0 - φ))
        const auto&  cpr        = model.cpr();
        const double phiOff     = model.phiOff();
        const double ic         = model.ic();
        double       ic_sin_phi = 0.0;
        if (cpr.size() == 1) {
            ic_sin_phi += ic * (cpr[0] * sin(1 * (temp.phi0_ - phiOff)));
        } else {
            for (int harm = 0; harm < static_cast<int>(cpr.size()); ++harm) {
                ic_sin_phi += ic * (cpr[harm] * sin((harm + 1) * (temp.phi0_ - phiOff)));
            }
        }
        temp.cTerm_ = -(((2 * model.c()) / (stepSize_)) * temp.vn1_)
                      + ((model.c() / (2.0 * (stepSize_))) * temp.vn2_);
        if (model.tDep()) { ic_sin_phi = temp.supercurrent(temp.phi0_); }
        if (jjScaled_) {
            jjScale_[idx]  = junction_scale(temp, step);
            ic_sin_phi    *= jjScale_[idx];
        }
        // -(hR / h + 2RC) * (Ic sin (φ0) - 2C / h Vp1 + C/2h Vp2 + It)
        b_[temp.indexInfo.currentIndex_.value()]
                = (temp.matrixInfo.nonZeros_.back())
                  * (ic_sin_phi - (((2 * model.c()) / (stepSize_)) * temp.vn1_)
                     + ((model.c() / (2.0 * (stepSize_))) * temp.vn2_) + temp.it_);

        // ---- Final history update (as in your original code) ----
        temp.vn2_ = temp.vn1_;
    }
}

// Supercurrent scale of a junction for this step (upstream 3.1): a gate-controlled junction (GC=) is suppressed
// linearly by the gate node's voltage over GWIDTH, and ICNOISE= adds a fractional critical-current fluctuation.
double Simulation::junction_scale(JJ& temp, double step) {
    double gateFactor = 1.0;
    if (temp.gateIndex_) {
        const double signal  = x_[temp.gateIndex_.value()];
        double       voltage = signal;
        if (atyp_ == AnalysisType::Phase) {
            voltage       = Constants::SIGMA * (3.0 * signal - 4.0 * temp.gatePn1_ + temp.gatePn2_) / (2.0 * stepSize_);
            temp.gatePn2_ = temp.gatePn1_;
            temp.gatePn1_ = signal;
        }
        gateFactor = std::clamp(1.0 - std::abs(voltage) / temp.model_.gwidth(), 0.0, 1.0);
    }
    double dIc = temp.icNoise ? temp.icNoise.value().value(step) : 0.0;
    if (dIc < -0.99) { dIc = -0.99; }
    return gateFactor * (1.0 + dIc);
}

void Simulation::corrector_jj(Matrix& mObj) {
    const int64_t nJJ = static_cast<int64_t>(jjs_.size());
    for (int64_t iter = 0; iter < correctorIter_; ++iter) {
        double maxDiff     = 0.0;
        bool   corrNeedsLU = false;
        for (int64_t idx = 0; idx < nJJ; ++idx) {
            auto&  temp    = jjs_[idx];
            double nodeVal = 0.0;
            if (temp.indexInfo.posIndex_ && !temp.indexInfo.negIndex_) {
                nodeVal = x_[temp.indexInfo.posIndex_.value()];
            } else if (!temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                nodeVal = -x_[temp.indexInfo.negIndex_.value()];
            } else if (temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
                nodeVal = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
            }
            const double phiNew = (atyp_ == AnalysisType::Phase) ? nodeVal : x_[temp.variableIndex_];
            const double vNew   = (atyp_ == AnalysisType::Phase) ? x_[temp.variableIndex_] : nodeVal;
            const double diff   = std::abs(phiNew - temp.phi0_);
            if (diff > maxDiff) { maxDiff = diff; }
            temp.phi0_        = 0.5 * (temp.phi0_ + phiNew);
            const auto& model = temp.model_;
            if (model.rtype() == 1) {
                if (temp.update_value(vNew)) {
                    const double newNz         = temp.matrixInfo.nonZeros_.back();
                    mObj.nz[temp.nzBackIndex_] = newNz;
#ifndef SLU
                    if (usePartitions_) {
                        const int64_t p                      = jjPartIdx_[idx];
                        partitions_[p].nz[jjPartNzIdx_[idx]] = newNz;
                        partitions_[p].needsLU               = true;
                    }
#endif
                    corrNeedsLU = true;
                }
            }
            const auto&  cpr        = model.cpr();
            const double phiOff     = model.phiOff();
            const double ic         = model.ic();
            double       ic_sin_phi = 0.0;
            if (cpr.size() == 1) {
                ic_sin_phi += ic * (cpr[0] * sin(1 * (temp.phi0_ - phiOff)));
            } else {
                for (int harm = 0; harm < static_cast<int>(cpr.size()); ++harm) {
                    ic_sin_phi += ic * (cpr[harm] * sin((harm + 1) * (temp.phi0_ - phiOff)));
                }
            }
            if (model.tDep()) { ic_sin_phi = temp.supercurrent(temp.phi0_); }
            if (jjScaled_) { ic_sin_phi *= jjScale_[idx]; }
            b_[temp.indexInfo.currentIndex_.value()]
                    = (temp.matrixInfo.nonZeros_.back()) * (ic_sin_phi + temp.cTerm_ + temp.it_);
        }
        if (maxDiff <= correctorTol_ && !corrNeedsLU) { break; }
        if (corrNeedsLU) { refactor_lu(mObj); }
        solve_lu(mObj);
    }
}

void Simulation::handle_vs(Matrix& mObj, const int64_t& i, double& step, double factor) {
    for (auto& temp : vsources_) {
        JoSIM::NodeConfig& nc = temp.indexInfo.nodeConfig_;
        if (atyp_ == AnalysisType::Voltage) {
            // Vn
            b_[temp.indexInfo.currentIndex_.value()] = mObj.sourcegen[temp.sourceIndex_].value(step);
        } else if (atyp_ == AnalysisType::Phase) {
            if (nc == NodeConfig::POSGND) {
                temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
            } else if (nc == NodeConfig::GNDNEG) {
                temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
            } else if (nc == NodeConfig::POSNEG) {
                temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
            } else {
                // This branch is only taken as a result of a GND-GND short-circuited voltage source.
                // In this case, the matrix is singular and the program will throw an error.
                // Without this branch, the program could crash due to std::bad_optional_access.
                temp.pn1_ = 0.0;
            }
            // (2e/hbar)(2h/3)Vn + (4/3)φn-1 - (1/3)φn-2
            b_[temp.indexInfo.currentIndex_.value()] = (temp.pn1_ + (1.0 / 3.0) * (temp.pn1_ - temp.pn2_))
                                                       + ((2 * stepSize_ * factor) / (3 * Constants::SIGMA))
                                                                 * (mObj.sourcegen[temp.sourceIndex_].value(step));
            temp.pn4_ = temp.pn3_;
            temp.pn3_ = temp.pn2_;
            temp.pn2_ = temp.pn1_;
        }
    }
}

void Simulation::handle_ps(Matrix& mObj, const int64_t& i, double& step, double factor) {
    // Steps since the first simulated step (the first startup step, else t = 0). The source's history before
    // that step is zero, as in upstream 3.0 (3ec0525); without startup this is the fork's original step count.
    const int64_t totalStep = (i < 0) ? (i - firstStepIdx_) : (-firstStepIdx_ + i * subSteps_ + subStepIdx_);
    for (auto& temp : psources_) {
        auto& src = mObj.sourcegen[temp.sourceIndex_];
        if (src.stateful() || capacitorIC_) {
            // A noise waveform cannot be re-sampled at earlier times, and after capacitor IC= the source's history
            // before t = 0 is the solved initial state: difference the samples it applied (upstream).
            const double phase = src.value(step);
            b_[temp.indexInfo.currentIndex_.value()]
                    = (atyp_ == AnalysisType::Phase)
                              ? phase
                              : (Constants::SIGMA / (stepSize_ * factor)) * (1.5 * phase - 2.0 * temp.pn1_ + 0.5 * temp.pn2_);
            temp.pn2_ = temp.pn1_;
            temp.pn1_ = phase;
            continue;
        }
        if (atyp_ == AnalysisType::Phase) {
            // φn
            b_[temp.indexInfo.currentIndex_.value()] = mObj.sourcegen[temp.sourceIndex_].value(step);
        } else if (atyp_ == AnalysisType::Voltage) {
            // Without startup steps the source has no history before t = 0; after them, its earlier samples are
            // the ones applied during startup (upstream 3ec0525), so the full BDF2 form applies at once.
            if (totalStep == 0) {
                b_[temp.indexInfo.currentIndex_.value()]
                        = (Constants::SIGMA / (stepSize_ * factor))
                          * ((3.0 / 2.0) * (mObj.sourcegen[temp.sourceIndex_].value(step)));
            } else if (totalStep == 1) {
                b_[temp.indexInfo.currentIndex_.value()]
                        = (Constants::SIGMA / (stepSize_ * factor))
                          * ((3.0 / 2.0) * (mObj.sourcegen[temp.sourceIndex_].value(step))
                             - 2.0 * (mObj.sourcegen[temp.sourceIndex_].value(step - (stepSize_ * factor))));
            } else {
                b_[temp.indexInfo.currentIndex_.value()]
                        = (Constants::SIGMA / (stepSize_ * factor))
                          * ((3.0 / 2.0) * (mObj.sourcegen[temp.sourceIndex_].value(step))
                             - 2.0 * (mObj.sourcegen[temp.sourceIndex_].value(step - (stepSize_ * factor)))
                             + 0.5 * (mObj.sourcegen[temp.sourceIndex_].value(step - (2 * stepSize_ * factor))));
            }
        }
    }
}

void Simulation::handle_ccvs(Matrix& mObj) {
    if (atyp_ != AnalysisType::Phase) { return; }
    for (auto& temp : ccvss_) {
        if (temp.indexInfo.posIndex_ && !temp.indexInfo.negIndex_) {
            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()];
        } else if (!temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
            temp.pn1_ = -x_[temp.indexInfo.negIndex_.value()];
        } else if (temp.indexInfo.posIndex_ && temp.indexInfo.negIndex_) {
            temp.pn1_ = x_[temp.indexInfo.posIndex_.value()] - x_[temp.indexInfo.negIndex_.value()];
        } else {
            temp.pn1_ = 0.0;
        }
        b_[temp.indexInfo.currentIndex_.value()] = temp.pn1_ + (1.0 / 3.0) * (temp.pn1_ - temp.pn2_);
        temp.pn4_                                = temp.pn3_;
        temp.pn3_                                = temp.pn2_;
        temp.pn2_                                = temp.pn1_;
    }
}

void Simulation::handle_vccs(Matrix& mObj) {
    if (atyp_ != AnalysisType::Phase) { return; }
    for (auto& temp : vccss_) {
        if (temp.posIndex2_ && !temp.negIndex2_) {
            temp.pn1_ = x_[temp.posIndex2_.value()];
        } else if (!temp.posIndex2_ && temp.negIndex2_) {
            temp.pn1_ = -x_[temp.negIndex2_.value()];
        } else if (temp.posIndex2_ && temp.negIndex2_) {
            temp.pn1_ = x_[temp.posIndex2_.value()] - x_[temp.negIndex2_.value()];
        } else {
            temp.pn1_ = 0.0;
        }
        b_[temp.indexInfo.currentIndex_.value()] = temp.pn1_ + (1.0 / 3.0) * (temp.pn1_ - temp.pn2_);
        temp.pn4_                                = temp.pn3_;
        temp.pn3_                                = temp.pn2_;
        temp.pn2_                                = temp.pn1_;
    }
}

void Simulation::handle_tx(Matrix& mObj, const int64_t& i, double& step, double factor) {
    (void) mObj;
    (void) step;
    for (auto& temp : txlines_) {
        // Z0
        double&            Z       = temp.netlistInfo.value_;
        // Td == k
        int64_t&           k       = temp.timestepDelay_;
        // Shorthands
        JoSIM::NodeConfig &nc      = temp.indexInfo.nodeConfig_, &nc2 = temp.nodeConfig2_;
        int_o &            posInd  = temp.indexInfo.posIndex_, &negInd = temp.indexInfo.negIndex_, &posInd2 = temp.posIndex2_,
              &negInd2             = temp.negIndex2_;
        int64_t &          curInd  = temp.indexInfo.currentIndex_.value(), &curInd2 = temp.currentIndex2_;
        const int64_t      effStep = temp.loadedSteps_ + i;

        // Record the completed previous step into the transmission line's circular ring buffer
        if (i > 0 || subStepIdx_ > 0) {
            double v1_prev = 0.0;
            if (nc == NodeConfig::POSGND) {
                v1_prev = x_[posInd.value()];
            } else if (nc == NodeConfig::GNDNEG) {
                v1_prev = -x_[negInd.value()];
            } else if (nc == NodeConfig::POSNEG) {
                v1_prev = x_[posInd.value()] - x_[negInd.value()];
            }
            double v2_prev = 0.0;
            if (nc2 == NodeConfig::POSGND) {
                v2_prev = x_[posInd2.value()];
            } else if (nc2 == NodeConfig::GNDNEG) {
                v2_prev = -x_[negInd2.value()];
            } else if (nc2 == NodeConfig::POSNEG) {
                v2_prev = x_[posInd2.value()] - x_[negInd2.value()];
            }
            if (subStepIdx_ == 0 && i > 0) {
                temp.hist_[(effStep - 1) % temp.histSize_] = {v1_prev, v2_prev, x_[curInd], x_[curInd2]};
            }
            if (atyp_ == AnalysisType::Phase) {
                temp.n2_1_ = temp.n1_1_;
                temp.n2_2_ = temp.n1_2_;
                temp.n1_1_ = v1_prev;
                temp.n1_2_ = v2_prev;
            }
        }

        if (subSteps_ > 1) {
            const double sTilde = static_cast<double>(i - 1)
                                  + static_cast<double>(subStepIdx_ + 1) / static_cast<double>(subSteps_);
            const double uDel   = static_cast<double>(temp.loadedSteps_) + sTilde
                                  - (static_cast<double>(k) + temp.fracDelay_);
            const double stepU  = 1.0 / static_cast<double>(subSteps_);
            auto         eval_hist = [&](double u, int field) -> double {
                if (u < 0.0) { return 0.0; }
                const int64_t maxSlot = std::max<int64_t>(0, effStep - 1);
                const int64_t mc      = std::min<int64_t>(maxSlot, static_cast<int64_t>(std::ceil(u - 1e-12)));
                const double  ac      = std::max(0.0, std::min(1.0, static_cast<double>(mc) - u));
                const auto&   e0      = temp.hist_[mc % temp.histSize_];
                const double  s0      = (field == 0) ? e0.v1 : ((field == 1) ? e0.v2 : ((field == 2) ? e0.i1 : e0.i2));
                double        s1      = 0.0;
                if (mc >= 1) {
                    const auto& e1 = temp.hist_[(mc - 1) % temp.histSize_];
                    s1             = (field == 0) ? e1.v1 : ((field == 1) ? e1.v2 : ((field == 2) ? e1.i1 : e1.i2));
                }
                return s0 - ac * (s0 - s1);
            };
            if (atyp_ == AnalysisType::Voltage) {
                if (uDel >= 0.0) {
                    temp.nk_1_         = eval_hist(uDel, 0);
                    temp.nk_2_         = eval_hist(uDel, 1);
                    const double  I1nk = eval_hist(uDel, 2);
                    const double  I2nk = eval_hist(uDel, 3);
                    b_[curInd]         = temp.atten_ * (Z * I2nk + temp.nk_2_);
                    b_[curInd2]        = temp.atten_ * (Z * I1nk + temp.nk_1_);
                }
            } else if (atyp_ == AnalysisType::Phase) {
                if (uDel >= 0.0) {
                    temp.nk_1_         = eval_hist(uDel, 0);
                    temp.nk_2_         = eval_hist(uDel, 1);
                    temp.nk1_1_        = eval_hist(uDel - stepU, 0);
                    temp.nk1_2_        = eval_hist(uDel - stepU, 1);
                    temp.nk2_1_        = eval_hist(uDel - 2.0 * stepU, 0);
                    temp.nk2_2_        = eval_hist(uDel - 2.0 * stepU, 1);
                    const double  I1nk = eval_hist(uDel, 2);
                    const double  I2nk = eval_hist(uDel, 3);
                    b_[curInd]         = temp.n1_1_
                                 + ((1.0 / 3.0) * (temp.n1_1_ - temp.n2_1_)
                                    + temp.atten_
                                              * ((Z / Constants::SIGMA) * ((2.0 * stepSize_ * factor) / 3.0) * I2nk
                                                 + ((temp.nk_2_ - temp.nk1_2_) - (1.0 / 3.0) * (temp.nk1_2_ - temp.nk2_2_))));
                    b_[curInd2] = temp.n1_2_
                                  + ((1.0 / 3.0) * (temp.n1_2_ - temp.n2_2_)
                                     + temp.atten_
                                               * ((Z / Constants::SIGMA) * ((2.0 * stepSize_ * factor) / 3.0) * I1nk
                                                  + ((temp.nk_1_ - temp.nk1_1_) - (1.0 / 3.0) * (temp.nk1_1_ - temp.nk2_1_))));
                } else {
                    b_[curInd]  = temp.n1_1_ + (1.0 / 3.0) * (temp.n1_1_ - temp.n2_1_);
                    b_[curInd2] = temp.n1_2_ + (1.0 / 3.0) * (temp.n1_2_ - temp.n2_2_);
                }
            }
            continue;
        }

        if (temp.fracDelay_ > 0.0) {
            const double alpha     = temp.fracDelay_;
            auto         interp_v1 = [&](int64_t m) -> double {
                if (m < 0) { return 0.0; }
                const double s0 = temp.hist_[m % temp.histSize_].v1;
                const double s1 = (m >= 1) ? temp.hist_[(m - 1) % temp.histSize_].v1 : 0.0;
                return s0 - alpha * (s0 - s1);
            };
            auto interp_v2 = [&](int64_t m) -> double {
                if (m < 0) { return 0.0; }
                const double s0 = temp.hist_[m % temp.histSize_].v2;
                const double s1 = (m >= 1) ? temp.hist_[(m - 1) % temp.histSize_].v2 : 0.0;
                return s0 - alpha * (s0 - s1);
            };
            auto interp_i1 = [&](int64_t m) -> double {
                if (m < 0) { return 0.0; }
                const double s0 = temp.hist_[m % temp.histSize_].i1;
                const double s1 = (m >= 1) ? temp.hist_[(m - 1) % temp.histSize_].i1 : 0.0;
                return s0 - alpha * (s0 - s1);
            };
            auto interp_i2 = [&](int64_t m) -> double {
                if (m < 0) { return 0.0; }
                const double s0 = temp.hist_[m % temp.histSize_].i2;
                const double s1 = (m >= 1) ? temp.hist_[(m - 1) % temp.histSize_].i2 : 0.0;
                return s0 - alpha * (s0 - s1);
            };
            if (atyp_ == AnalysisType::Voltage) {
                if (effStep >= k) {
                    const int64_t m    = effStep - k;
                    temp.nk_1_         = interp_v1(m);
                    temp.nk_2_         = interp_v2(m);
                    const double  I1nk = interp_i1(m);
                    const double  I2nk = interp_i2(m);
                    b_[curInd]         = temp.atten_ * (Z * I2nk + temp.nk_2_);
                    b_[curInd2]        = temp.atten_ * (Z * I1nk + temp.nk_1_);
                }
            } else if (atyp_ == AnalysisType::Phase) {
                if (effStep >= k) {
                    const int64_t m    = effStep - k;
                    temp.nk_1_         = interp_v1(m);
                    temp.nk_2_         = interp_v2(m);
                    temp.nk1_1_        = interp_v1(m - 1);
                    temp.nk1_2_        = interp_v2(m - 1);
                    temp.nk2_1_        = interp_v1(m - 2);
                    temp.nk2_2_        = interp_v2(m - 2);
                    const double  I1nk = interp_i1(m);
                    const double  I2nk = interp_i2(m);
                    b_[curInd]         = temp.n1_1_
                                 + ((1.0 / 3.0) * (temp.n1_1_ - temp.n2_1_)
                                    + temp.atten_
                                              * ((Z / Constants::SIGMA) * ((2.0 * stepSize_ * factor) / 3.0) * I2nk
                                                 + ((temp.nk_2_ - temp.nk1_2_) - (1.0 / 3.0) * (temp.nk1_2_ - temp.nk2_2_))));
                    b_[curInd2] = temp.n1_2_
                                  + ((1.0 / 3.0) * (temp.n1_2_ - temp.n2_2_)
                                     + temp.atten_
                                               * ((Z / Constants::SIGMA) * ((2.0 * stepSize_ * factor) / 3.0) * I1nk
                                                  + ((temp.nk_1_ - temp.nk1_1_) - (1.0 / 3.0) * (temp.nk1_1_ - temp.nk2_1_))));
                } else {
                    b_[curInd]  = temp.n1_1_ + (1.0 / 3.0) * (temp.n1_1_ - temp.n2_1_);
                    b_[curInd2] = temp.n1_2_ + (1.0 / 3.0) * (temp.n1_2_ - temp.n2_2_);
                }
            }
            continue;
        }
        if (atyp_ == AnalysisType::Voltage) {
            if (effStep >= k) {
                const auto& h_k = temp.hist_[(effStep - k) % temp.histSize_];
                temp.nk_1_      = h_k.v1;
                temp.nk_2_      = h_k.v2;
                // I1 = gamma * (ZI2n-k + V2n-k)
                b_[curInd]      = temp.atten_ * (Z * h_k.i2 + temp.nk_2_);
                // I2 = gamma * (ZI1n-k + V1n-k)
                b_[curInd2]     = temp.atten_ * (Z * h_k.i1 + temp.nk_1_);
            }
        } else if (atyp_ == AnalysisType::Phase) {
            if (effStep >= k) {
                const int64_t m    = effStep - k;
                const auto&   h_k  = temp.hist_[m % temp.histSize_];
                temp.nk_1_         = h_k.v1;
                temp.nk_2_         = h_k.v2;
                const double  I1nk = h_k.i1;
                const double  I2nk = h_k.i2;
                if (effStep == k) {
                    // I1 = (4/3)φ1n-1 - (1/3)φ1n-2 + gamma * (Z(2e/hbar)(2h/3)I2n-k + φ2n-k)
                    b_[curInd]  = temp.n1_1_
                                 + ((1.0 / 3.0) * (temp.n1_1_ - temp.n2_1_)
                                    + temp.atten_
                                              * ((Z / Constants::SIGMA) * ((2.0 * stepSize_ * factor) / 3.0) * I2nk
                                                 + temp.nk_2_));
                    // I2 = (4/3)φ2n-1 - (1/3)φ2n-2 + gamma * (Z(2e/hbar)(2h/3)I1n-k + φ1n-k)
                    b_[curInd2] = temp.n1_2_
                                  + ((1.0 / 3.0) * (temp.n1_2_ - temp.n2_2_)
                                     + temp.atten_
                                               * ((Z / Constants::SIGMA) * ((2.0 * stepSize_ * factor) / 3.0) * I1nk
                                                  + temp.nk_1_));
                } else if (effStep == k + 1) {
                    const auto& h_k1 = temp.hist_[(m - 1) % temp.histSize_];
                    temp.nk1_1_      = h_k1.v1;
                    temp.nk1_2_      = h_k1.v2;
                    // I1 = (4/3)φ1n-1 - (1/3)φ1n-2 +
                    //      gamma * (Z(2e/hbar)(2h/3)I2n-k + φ2n-k - (4/3)φ2n-k-1)
                    b_[curInd]       = temp.n1_1_
                                 + ((1.0 / 3.0) * (temp.n1_1_ - temp.n2_1_)
                                    + temp.atten_
                                              * ((Z / Constants::SIGMA) * ((2.0 * stepSize_ * factor) / 3.0) * I2nk
                                                 + ((temp.nk_2_ - temp.nk1_2_) - (1.0 / 3.0) * temp.nk1_2_)));
                    // I2 = (4/3)φ2n-1 - (1/3)φ2n-2 +
                    //      gamma * (Z(2e/hbar)(2h/3)I1n-k + φ1n-k - (4/3)φ1n-k-1)
                    b_[curInd2] = temp.n1_2_
                                  + ((1.0 / 3.0) * (temp.n1_2_ - temp.n2_2_)
                                     + temp.atten_
                                               * ((Z / Constants::SIGMA) * ((2.0 * stepSize_ * factor) / 3.0) * I1nk
                                                  + ((temp.nk_1_ - temp.nk1_1_) - (1.0 / 3.0) * temp.nk1_1_)));
                } else if (effStep > k + 1) {
                    const auto& h_k1 = temp.hist_[(m - 1) % temp.histSize_];
                    const auto& h_k2 = temp.hist_[(m - 2) % temp.histSize_];
                    temp.nk1_1_      = h_k1.v1;
                    temp.nk1_2_      = h_k1.v2;
                    temp.nk2_1_      = h_k2.v1;
                    temp.nk2_2_      = h_k2.v2;
                    // I1 = (4/3)φ1n-1 - (1/3)φ1n-2 +
                    //      gamma * (Z(2e/hbar)(2h/3)I2n-k + φ2n-k - (4/3)φ2n-k-1 + (1/3)φ2n-k-2)
                    b_[curInd]       = temp.n1_1_
                                 + ((1.0 / 3.0) * (temp.n1_1_ - temp.n2_1_)
                                    + temp.atten_
                                              * ((Z / Constants::SIGMA) * ((2.0 * stepSize_ * factor) / 3.0) * I2nk
                                                 + ((temp.nk_2_ - temp.nk1_2_) - (1.0 / 3.0) * (temp.nk1_2_ - temp.nk2_2_))));
                    // I2 = (4/3)φ2n-1 - (1/3)φ2n-2 +
                    //      gamma * (Z(2e/hbar)(2h/3)I1n-k + φ1n-k - (4/3)φ1n-k-1 + (1/3)φ1n-k-2)
                    b_[curInd2] = temp.n1_2_
                                  + ((1.0 / 3.0) * (temp.n1_2_ - temp.n2_2_)
                                     + temp.atten_
                                               * ((Z / Constants::SIGMA) * ((2.0 * stepSize_ * factor) / 3.0) * I1nk
                                                  + ((temp.nk_1_ - temp.nk1_1_) - (1.0 / 3.0) * (temp.nk1_1_ - temp.nk2_1_))));
                }
                if (capacitorIC_ && i <= k + 1) {
                    const auto before = [&](int_o positive, int_o negative, size_t sample) {
                        return (positive ? results.phaseBefore.at(*positive).at(sample) : 0.0)
                             - (negative ? results.phaseBefore.at(*negative).at(sample) : 0.0);
                    };
                    // Recover the launch voltage at t=0 from its consistent
                    // phase history, while retaining zero incoming waves for t<TD.
                    const auto correction = [&](int_o positive, int_o negative) {
                        return i == k ? -(4.0 / 3.0) * before(positive, negative, 0)
                                          + (1.0 / 3.0) * before(positive, negative, 1)
                                      : (1.0 / 3.0) * before(positive, negative, 0);
                    };
                    b_.at(curInd) += correction(posInd2, negInd2);
                    b_.at(curInd2) += correction(posInd, negInd);
                }
            } else {
                // I1 = (4/3)φ1n-1 - (1/3)φ1n-2
                b_[curInd]  = temp.n1_1_ + (1.0 / 3.0) * (temp.n1_1_ - temp.n2_1_);
                // I2 = (4/3)φ2n-1 - (1/3)φ2n-2
                b_[curInd2] = temp.n1_2_ + (1.0 / 3.0) * (temp.n1_2_ - temp.n2_2_);
            }
        }
    }
}

void Simulation::handle_nanowires(Matrix& mObj, int64_t& i, double& step, double factor) {
    if (nanowires_.empty()) { return; }
    const double h = stepSize_ * factor;
    for (auto& nw : nanowires_) {
        const int64_t curIdx = nw.indexInfo.currentIndex_.value();
        const double  iCh    = (i > 0 || subStepIdx_ > 0) ? x_[curIdx] : 0.0;
        double        iGate  = 0.0;
        if (nw.gateCurIndex_ >= 0) {
            iGate = (i > 0 || subStepIdx_ > 0) ? x_[nw.gateCurIndex_] : 0.0;
        } else if (nw.gateSourceIndex_ >= 0) {
            iGate = mObj.sourcegen[nw.gateSourceIndex_].value(std::max(0.0, step - h));
        }

        if (atyp_ == AnalysisType::Phase) {
            if (i > 0 || subStepIdx_ > 0) {
                const double phiRn1 = nw.prevRhs_ + ((2.0 * h) / (3.0 * Constants::SIGMA)) * nw.rCh_ * iCh;
                nw.phiRn2_          = nw.phiRn1_;
                nw.phiRn1_          = phiRn1;
            }
            const double rhs = nw.phiRn1_ + (1.0 / 3.0) * (nw.phiRn1_ - nw.phiRn2_);
            nw.prevRhs_      = rhs;
            b_[curIdx]       = rhs;
        } else {
            b_[curIdx] = -(2.0 * nw.lch_ / h) * iCh + (nw.lch_ / (2.0 * h)) * nw.In2_;
            nw.In4_    = nw.In3_;
            nw.In3_    = nw.In2_;
            nw.In2_    = iCh;
        }

        if ((i > 0 || subStepIdx_ > 0) && nw.step_hotspot(iCh, iGate, h)) {
            if (nw.nzBackIndex_ >= 0) {
                mObj.nz[nw.nzBackIndex_] = nw.matrixInfo.nonZeros_.back();
            }
            needsLU_ = true;
        }
    }
}

void Simulation::save_state(const std::string& filename, const Matrix& mObj, int64_t currentStep) const {
    std::ofstream out(filename, std::ios::out | std::ios::binary);
    if (!out.is_open()) {
        Errors::output_errors(OutputErrors::CANNOT_OPEN_FILE, filename);
        return;
    }
    const char     magic[8] = {'J', 'O', 'S', 'I', 'M', 'S', 'T', 'A'};
    const uint32_t version  = 2;
    out.write(magic, 8);
    out.write(reinterpret_cast<const char*>(&version), sizeof(uint32_t));
    auto write_u64 = [&](uint64_t v) { out.write(reinterpret_cast<const char*>(&v), sizeof(uint64_t)); };
    auto write_f64 = [&](double v) { out.write(reinterpret_cast<const char*>(&v), sizeof(double)); };

    write_u64(static_cast<uint64_t>(x_.size()));
    out.write(reinterpret_cast<const char*>(x_.data()), static_cast<std::streamsize>(x_.size() * sizeof(double)));

    write_u64(static_cast<uint64_t>(jjs_.size()));
    for (const auto& jj : jjs_) {
        const double vals[13] = {jj.pn1_,
                                 jj.pn2_,
                                 jj.pn3_,
                                 jj.pn4_,
                                 jj.vn1_,
                                 jj.vn2_,
                                 jj.vn3_,
                                 jj.vn4_,
                                 jj.vn5_,
                                 jj.vn6_,
                                 jj.phi0_,
                                 jj.it_,
                                 jj.matrixInfo.nonZeros_.back()};
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }

    write_u64(static_cast<uint64_t>(inductors_.size()));
    for (const auto& ind : inductors_) {
        const double vals[3] = {ind.In2_, ind.In3_, ind.In4_};
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }

    write_u64(static_cast<uint64_t>(resistors_.size()));
    for (const auto& res : resistors_) {
        const double vals[4] = {res.pn1_, res.pn2_, res.pn3_, res.pn4_};
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }

    write_u64(static_cast<uint64_t>(capacitors_.size()));
    for (const auto& cap : capacitors_) {
        const double vals[7] = {cap.pn1_, cap.pn2_, cap.pn3_, cap.pn4_, cap.pn5_, cap.pn6_, cap.pn7_};
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }

    write_u64(static_cast<uint64_t>(vsources_.size()));
    for (const auto& vs : vsources_) {
        const double vals[4] = {vs.pn1_, vs.pn2_, vs.pn3_, vs.pn4_};
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }

    write_u64(static_cast<uint64_t>(ccvss_.size()));
    for (const auto& ccvs : ccvss_) {
        const double vals[4] = {ccvs.pn1_, ccvs.pn2_, ccvs.pn3_, ccvs.pn4_};
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }

    write_u64(static_cast<uint64_t>(vccss_.size()));
    for (const auto& vccs : vccss_) {
        const double vals[4] = {vccs.pn1_, vccs.pn2_, vccs.pn3_, vccs.pn4_};
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }

    write_u64(static_cast<uint64_t>(txlines_.size()));
    for (const auto& tx : txlines_) {
        std::vector<TransmissionLine::TxHistEntry> histCopy = tx.hist_;
        double                                     n1_1     = tx.n1_1_;
        double                                     n1_2     = tx.n1_2_;
        double                                     n2_1     = tx.n2_1_;
        double                                     n2_2     = tx.n2_2_;
        int64_t                                    effSteps = tx.loadedSteps_;
        if (currentStep >= 0 && tx.histSize_ > 0) {
            const JoSIM::NodeConfig nc     = tx.indexInfo.nodeConfig_;
            const JoSIM::NodeConfig nc2    = tx.nodeConfig2_;
            double                  v1Curr = 0.0;
            if (nc == NodeConfig::POSGND) {
                v1Curr = x_[tx.indexInfo.posIndex_.value()];
            } else if (nc == NodeConfig::GNDNEG) {
                v1Curr = -x_[tx.indexInfo.negIndex_.value()];
            } else if (nc == NodeConfig::POSNEG) {
                v1Curr = x_[tx.indexInfo.posIndex_.value()] - x_[tx.indexInfo.negIndex_.value()];
            }
            double v2Curr = 0.0;
            if (nc2 == NodeConfig::POSGND) {
                v2Curr = x_[tx.posIndex2_.value()];
            } else if (nc2 == NodeConfig::GNDNEG) {
                v2Curr = -x_[tx.negIndex2_.value()];
            } else if (nc2 == NodeConfig::POSNEG) {
                v2Curr = x_[tx.posIndex2_.value()] - x_[tx.negIndex2_.value()];
            }
            const int64_t slot = (tx.loadedSteps_ + currentStep) % tx.histSize_;
            histCopy[slot] = {v1Curr, v2Curr, x_[tx.indexInfo.currentIndex_.value()], x_[tx.currentIndex2_]};
            effSteps       = tx.loadedSteps_ + currentStep + 1;
            n2_1           = tx.n1_1_;
            n2_2           = tx.n1_2_;
            n1_1           = v1Curr;
            n1_2           = v2Curr;
        }
        const double vals[10] = {n1_1,
                                 n1_2,
                                 n2_1,
                                 n2_2,
                                 tx.nk_1_,
                                 tx.nk_2_,
                                 tx.nk1_1_,
                                 tx.nk1_2_,
                                 tx.nk2_1_,
                                 tx.nk2_2_};
        out.write(reinterpret_cast<const char*>(vals), sizeof(vals));
        write_u64(static_cast<uint64_t>(effSteps));
        write_u64(static_cast<uint64_t>(histCopy.size()));
        if (!histCopy.empty()) {
            out.write(reinterpret_cast<const char*>(histCopy.data()),
                      static_cast<std::streamsize>(histCopy.size() * sizeof(TransmissionLine::TxHistEntry)));
        }
    }
    (void) write_f64;
    (void) mObj;
}

void Simulation::load_state(const std::string& filename, Matrix& mObj) {
    std::ifstream in(filename, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
        Errors::input_errors(InputErrors::CANNOT_OPEN_FILE, filename);
        return;
    }
    char     magic[8] = {};
    uint32_t version  = 0;
    in.read(magic, 8);
    in.read(reinterpret_cast<char*>(&version), sizeof(uint32_t));
    if (std::string(magic, 8) != "JOSIMSTA" || (version != 1 && version != 2)) {
        Errors::input_errors(InputErrors::CANNOT_OPEN_FILE, filename);
        return;
    }
    auto read_u64 = [&]() -> uint64_t {
        uint64_t v = 0;
        in.read(reinterpret_cast<char*>(&v), sizeof(uint64_t));
        return v;
    };

    const uint64_t xLen = read_u64();
    if (xLen == x_.size()) {
        in.read(reinterpret_cast<char*>(x_.data()), static_cast<std::streamsize>(xLen * sizeof(double)));
    } else {
        std::vector<double> tmp(xLen);
        in.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(xLen * sizeof(double)));
        const size_t copyLen = std::min<size_t>(x_.size(), tmp.size());
        std::copy(tmp.begin(), tmp.begin() + copyLen, x_.begin());
    }

    const uint64_t nJJ      = read_u64();
    bool           nzChange = false;
    for (uint64_t i = 0; i < nJJ; ++i) {
        double vals[13] = {};
        in.read(reinterpret_cast<char*>(vals), sizeof(vals));
        if (i < jjs_.size()) {
            auto& jj = jjs_[i];
            jj.pn1_  = vals[0];
            jj.pn2_  = vals[1];
            jj.pn3_  = vals[2];
            jj.pn4_  = vals[3];
            jj.vn1_  = vals[4];
            jj.vn2_  = vals[5];
            jj.vn3_  = vals[6];
            jj.vn4_  = vals[7];
            jj.vn5_  = vals[8];
            jj.vn6_  = vals[9];
            jj.phi0_ = vals[10];
            jj.it_   = vals[11];
            if (jj.matrixInfo.nonZeros_.back() != vals[12]) {
                jj.matrixInfo.nonZeros_.back() = vals[12];
                mObj.nz[jj.nzBackIndex_]       = vals[12];
#ifndef SLU
                if (usePartitions_) {
                    const int64_t p               = jjPartIdx_[i];
                    partitions_[p].nz[jjPartNzIdx_[i]] = vals[12];
                    partitions_[p].needsLU        = true;
                }
#endif
                nzChange = true;
            }
        }
    }

    const uint64_t nInd = read_u64();
    for (uint64_t i = 0; i < nInd; ++i) {
        double vals[3] = {};
        in.read(reinterpret_cast<char*>(vals), sizeof(vals));
        if (i < inductors_.size()) {
            inductors_[i].In2_ = vals[0];
            inductors_[i].In3_ = vals[1];
            inductors_[i].In4_ = vals[2];
        }
    }

    const uint64_t nRes = read_u64();
    for (uint64_t i = 0; i < nRes; ++i) {
        double vals[4] = {};
        in.read(reinterpret_cast<char*>(vals), sizeof(vals));
        if (i < resistors_.size()) {
            resistors_[i].pn1_ = vals[0];
            resistors_[i].pn2_ = vals[1];
            resistors_[i].pn3_ = vals[2];
            resistors_[i].pn4_ = vals[3];
        }
    }

    const uint64_t nCap = read_u64();
    for (uint64_t i = 0; i < nCap; ++i) {
        double vals[7] = {};
        in.read(reinterpret_cast<char*>(vals), sizeof(vals));
        if (i < capacitors_.size()) {
            capacitors_[i].pn1_ = vals[0];
            capacitors_[i].pn2_ = vals[1];
            capacitors_[i].pn3_ = vals[2];
            capacitors_[i].pn4_ = vals[3];
            capacitors_[i].pn5_ = vals[4];
            capacitors_[i].pn6_ = vals[5];
            capacitors_[i].pn7_ = vals[6];
        }
    }

    const uint64_t nVS = read_u64();
    for (uint64_t i = 0; i < nVS; ++i) {
        double vals[4] = {};
        in.read(reinterpret_cast<char*>(vals), sizeof(vals));
        if (i < vsources_.size()) {
            vsources_[i].pn1_ = vals[0];
            vsources_[i].pn2_ = vals[1];
            vsources_[i].pn3_ = vals[2];
            vsources_[i].pn4_ = vals[3];
        }
    }

    const uint64_t nCCVS = read_u64();
    for (uint64_t i = 0; i < nCCVS; ++i) {
        double vals[4] = {};
        in.read(reinterpret_cast<char*>(vals), sizeof(vals));
        if (i < ccvss_.size()) {
            ccvss_[i].pn1_ = vals[0];
            ccvss_[i].pn2_ = vals[1];
            ccvss_[i].pn3_ = vals[2];
            ccvss_[i].pn4_ = vals[3];
        }
    }

    const uint64_t nVCCS = read_u64();
    for (uint64_t i = 0; i < nVCCS; ++i) {
        double vals[4] = {};
        in.read(reinterpret_cast<char*>(vals), sizeof(vals));
        if (i < vccss_.size()) {
            vccss_[i].pn1_ = vals[0];
            vccss_[i].pn2_ = vals[1];
            vccss_[i].pn3_ = vals[2];
            vccss_[i].pn4_ = vals[3];
        }
    }

    const uint64_t nTX = read_u64();
    for (uint64_t i = 0; i < nTX; ++i) {
        double vals[10] = {};
        in.read(reinterpret_cast<char*>(vals), sizeof(vals));
        uint64_t                                   effSteps = 0;
        std::vector<TransmissionLine::TxHistEntry> histRead;
        if (version >= 2) {
            effSteps                = read_u64();
            const uint64_t histSize = read_u64();
            histRead.resize(histSize);
            if (histSize > 0) {
                in.read(reinterpret_cast<char*>(histRead.data()),
                        static_cast<std::streamsize>(histSize * sizeof(TransmissionLine::TxHistEntry)));
            }
        }
        if (i < txlines_.size()) {
            txlines_[i].n1_1_  = vals[0];
            txlines_[i].n1_2_  = vals[1];
            txlines_[i].n2_1_  = vals[2];
            txlines_[i].n2_2_  = vals[3];
            txlines_[i].nk_1_  = vals[4];
            txlines_[i].nk_2_  = vals[5];
            txlines_[i].nk1_1_ = vals[6];
            txlines_[i].nk1_2_ = vals[7];
            txlines_[i].nk2_1_ = vals[8];
            txlines_[i].nk2_2_ = vals[9];
            if (version >= 2 && histRead.size() == static_cast<size_t>(txlines_[i].histSize_)) {
                txlines_[i].loadedSteps_ = static_cast<int64_t>(effSteps);
                txlines_[i].hist_        = std::move(histRead);
            }
        }
    }

    if (nzChange) { refactor_lu(mObj); }
}
