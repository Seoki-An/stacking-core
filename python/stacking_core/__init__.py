"""Python interface to stacking-core simulation, pose generation, and planning."""

from . import _native

__all__ = [
    "cuda_capabilities", "configure_excavator_ik", "excavator_ik_seed",
    "kernel_support_at_cells", "convex_polygon_distances", "convex_union_contains",
    "peak_excursion", "score_map",
    "Attachment", "BodyInstance", "BodyModel", "CollisionBodyPair",
    "CollisionPair", "ContactConfig", "ContactFeature", "ContactModel",
    "DirectPlanConfig", "DirectPlanProblem", "FreeMotionProblem",
    "GeometryInstanceId", "Grasp", "GraspAlmConfig", "GraspCandidate",
    "GraspContact", "GraspContactGeometry", "GraspContactSide",
    "GraspContactType", "GraspCostWeights", "GraspEvent", "GraspEventType",
    "GraspForceConfig", "GraspForceSolver", "GraspForceWeights", "GraspGenerationConfig",
    "GraspLinkBody", "GraspProfile", "GraspRefinementProfile", "GraspResult",
    "GraspSamplingConfig", "GraspSamplingProblem", "GraspSamplingStrategy",
    "GraspSeed", "GraspSeedResult",
    "GraspScoreWeights", "GraspSimulationConfig", "GraspTrustRegionConfig",
    "GraspedMotionProblem", "GripperModel", "InhandPlanConfig",
    "InhandPlanProblem", "InverseKinematicsConfig",
    "InverseKinematicsInitialization", "InverseKinematicsProblem",
    "InverseKinematicsResult", "JointGoal", "JointGraspCandidate",
    "KinematicModel", "KinematicState", "LimitSurfaceProjectionConfig",
    "LinkPoseGoal", "Mobility", "MotionLinkBody", "MotionMode",
    "MotionPlanningConfig", "MotionResult", "MotionRobot", "MotionWaypoint",
    "PhaseScene", "PickPlaceConfig", "PickPlaceProblem", "PlanCandidate",
    "PlanDiagnostic", "PlanResult", "PlanSegment", "PlannerFailure",
    "PlannerSolverStats", "PlannerTimings", "PlanningStage", "PoseGenerator", "PosegenConfig",
    "PosegenForceSolver", "PosegenForceSolverConfig", "PosegenForceSolverStats",
    "PosegenHausdorffConfig", "PosegenObjectiveConfig", "PosegenProblem",
    "PosegenResult", "PosegenProfile", "PosegenEvaluationProfile", "PosegenSolverStats", "PosegenTrustRegionConfig",
    "RegraspConfig", "RegraspProblem", "RobotState", "SceneSnapshot",
    "SceneIdConfig", "SceneIdConsensus", "SceneIdEvidence",
    "SceneIdEvaluation", "SceneIdGapEvaluation",
    "SceneIdIcpProxResult", "SceneIdIcpStatus", "SceneIdentifier",
    "SceneIdForceContact", "SceneIdForceSolverConfig",
    "SceneIdForceSolverStats",
    "SceneIdPhysicalProxResult", "SceneIdPhysicalStatus",
    "SceneIdResult", "SceneIdStatus",
    "SceneIdProblem", "SceneIdScanEvaluation", "SceneIdScanMatch",
    "SceneIdStone", "SceneIdStoneFit", "SceneIdSurface", "evaluate_sceneid",
    "evaluate_sceneid_scan", "sceneid_excavator_config", "sceneid_tabletop_config",
    "SceneView", "SimulationConfig", "SimulationResult", "Simulator",
    "SolveStatus", "SolverConfig", "SolverStats", "StablePoseConfig",
    "Trajectory", "TrajectorySample", "UrdfModel", "load_urdf_model",
    "generate_grasp_seeds", "refine_grasp_seeds",
    "refine_grasp_seeds_profiled", "sample_grasps",
    "MotionProfile", "MotionPlanner", "MotionCall", "MotionRequest", "solve_motion_batch", "GraspProblem", "GraspSimulationProblem", "GraspSimulationResult", "simulate_grasp", "simulate_grasp_batch", "solve_grasp_pose_batch", "JointGraspProblem", "JointGraspResult", "solve_joint_grasp", "solve_joint_grasp_batch", "solve_free_motion_profiled",
    "solve_grasped_motion_profiled", "solve_pick_place_traced",
    "solve_direct", "solve_free_motion", "solve_grasped_motion",
    "solve_inhand", "solve_inverse_kinematics", "solve_pick_place",
    "solve_regrasp",
]

globals().update({name: getattr(_native, name) for name in __all__})

if hasattr(_native, "CudaContext"):
    _cuda_names = ["CudaContext", "CudaWorkspace", "CudaSceneItem",
                   "CudaGraspForceContact", "CudaGraspForceProblem", "CudaGraspForceResult",
                   "CudaGraspForceSolver", "CudaGraspRefiner", "CudaGraspRefinementItem", "CudaGraspRefinementProfile",
                   "CudaMotionProfile", "CudaMotionSolver", "CudaMotionBatcher",
                   "configure_cuda_pick_place",
                   "CudaCapacity", "CudaStatus",
                   "CudaResource", "CudaJobStatus", "CudaPosegenBatchItem",
                   "CudaQueryKind", "CudaQueryStatus", "CudaTermination",
                   "CudaDirectionConfig", "CudaQuery", "CudaQueryResult",
                   "CudaPair", "CudaPairBatch", "CudaBody",
                   "CudaGeometryInstance", "CudaBatchSnapshot",
                   "CudaSimulator", "CudaSimulationProblem", "CudaSimulationPhase", "CudaRobustnessStopping",
                   "CudaSimulationStatus", "CudaSimulationResult", "CudaSimulationPhaseResult", "CudaSimulationSample",
                   "CudaSimulationGeometryFailure",
                   "CudaConstraintNode", "CudaConstraintContact", "CudaConstraintState",
                   "CudaConstraintProblem", "CudaConstraintStatus", "CudaConstraintResult", "CudaConstraintSolver",
                   "CudaForceNode", "CudaForceContact", "CudaForceState",
                   "CudaForceProblem", "CudaForceStatus", "CudaForceResult", "CudaForceSolver", "CudaPosegenStatus", "CudaPosegenResult", "CudaPoseGenerator"]
    if hasattr(_native, "CudaExcursionStopping"):
        _cuda_names.append("CudaExcursionStopping")
    __all__ += _cuda_names
    globals().update({name: getattr(_native, name) for name in _cuda_names})

if hasattr(_native, "evaluate_sceneid_scan_cuda"):
    __all__.extend(("SceneIdCudaScan", "evaluate_sceneid_scan_cuda"))
    SceneIdCudaScan = _native.SceneIdCudaScan
    evaluate_sceneid_scan_cuda = _native.evaluate_sceneid_scan_cuda
