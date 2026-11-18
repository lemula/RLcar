import zmq
import threading
import time
from . import LusterFrameStruct_pb2
from . import LusterFileEvaluation_pb2

# ── 帧数据接收 ──────────────────────────────────────────────

def Init():
    global _context, subscriber
    _context = zmq.Context()
    subscriber = _context.socket(zmq.SUB)

def Connnect(ip):
    subscriber.setsockopt(zmq.CONFLATE, 1)
    connectIp = "tcp://" + ip + ":6868"
    subscriber.connect(connectIp)
    subscriber.setsockopt_string(zmq.SUBSCRIBE, "")

def Close():
    return subscriber.close()

def ReceiveData(flag, observer=None):
    frame = LusterFrameStruct_pb2.Frame()
    if flag == 0:
        message = subscriber.recv()
    elif flag == 1:
        try:
            message = subscriber.recv(zmq.DONTWAIT)
        except zmq.Again:
            if observer is not None:
                observer("sdk_empty")
            return
    else:
        return
    if observer is not None:
        observer("sdk_recv", byte_count=len(message))
    try:
        frame.ParseFromString(message)
    except Exception as error:
        if observer is not None:
            observer("sdk_decode_error", reason=str(error))
        raise
    if observer is not None:
        observer("sdk_decoded", frame_id=int(frame.FrameId),
                 camera_sync_time=int(frame.uCameraSyncTime),
                 broadcast_time=int(frame.uBroadcastTime),
                 source_timestamp=int(frame.TimeStamp),
                 rigid_bodies=[dict(id=int(r.Id), name=r.Name, tracked=bool(r.IsTrack),
                                    quality_grade=int(r.QualityGrade)) for r in frame.rigidBodys])
    return frame

# ── 评估相关常量 ────────────────────────────────────────────

class EvalStatus:
    IDLE        = 0
    CAPTURING   = 1
    EVALUATING  = 2
    EVALUATED   = 3
    ERROR       = 4

# ── 评估客户端 ──────────────────────────────────────────────

_request_socket = None
_eval_lock = threading.Lock()
_eval_status = {"status": EvalStatus.IDLE, "msg": ""}
_eval_result = {}

def _req_connect(ip):
    global _request_socket
    _request_socket = _context.socket(zmq.REQ)
    _request_socket.setsockopt(zmq.SNDTIMEO, 2000)
    _request_socket.setsockopt(zmq.RCVTIMEO, 2000)
    _request_socket.setsockopt(zmq.REQ_RELAXED, 1)
    _request_socket.setsockopt(zmq.REQ_CORRELATE, 1)
    _request_socket.connect("tcp://" + ip + ":6869")

def RequestStartStopBroadcast(ip, bState):
    if _request_socket is None:
        _req_connect(ip)
    _request_socket.setsockopt(zmq.SNDTIMEO, 2000)
    _request_socket.setsockopt(zmq.RCVTIMEO, 2000)
    req = b"Req_1" if bState else b"Req_2"
    try:
        _request_socket.send(req)
        _request_socket.recv()
        return True
    except zmq.ZMQError:
        return False

def SetDataTransformConfigure(ip, broadCastParam):
    if _request_socket is None:
        _req_connect(ip)
    _request_socket.setsockopt(zmq.SNDTIMEO, 2000)
    _request_socket.setsockopt(zmq.RCVTIMEO, 2000)
    import struct
    # 字段顺序与对齐必须与 C++ 端 LST_BROADCAST_PARAM 一致:
    # int iTransFPS; bool bIsTransMarker; bool bIsTransRigidBody;
    # bool bIsTransSkeleton; 1字节 padding; int iUpAxis; int iSkeletonBonesType;
    data = struct.pack('i???xii',
        int(broadCastParam.get("iTransFPS", 120)),
        bool(broadCastParam.get("bIsTransMarker", True)),
        bool(broadCastParam.get("bIsTransRigidBody", False)),
        bool(broadCastParam.get("bIsTransSkeleton", True)),
        int(broadCastParam.get("iUpAxis", 0)),
        int(broadCastParam.get("iSkeletonBonesType", 1)))
    try:
        _request_socket.send(b"Req_3", zmq.SNDMORE)
        _request_socket.send(data)
        _request_socket.recv()
        return True
    except zmq.ZMQError:
        return False

def StartCapturing(path=""):
    if _request_socket is None:
        return -1, "Start capturing request failed: socket not connected."
    _request_socket.setsockopt(zmq.SNDTIMEO, 2000)
    _request_socket.setsockopt(zmq.RCVTIMEO, 2000)
    try:
        _request_socket.send_multipart([b"Req_4", path.encode("utf-8")])
        resp = _request_socket.recv()
        sys_msg = LusterFileEvaluation_pb2.SystemMessage()
        sys_msg.ParseFromString(resp)
        return sys_msg.systemStatus, sys_msg.msg
    except zmq.ZMQError:
        return -1, "Start capturing request failed."

def StopCapturing():
    if _request_socket is None:
        return -1, "Stop capturing request failed: socket not connected."
    _request_socket.setsockopt(zmq.SNDTIMEO, 2000)
    _request_socket.setsockopt(zmq.RCVTIMEO, 2000)
    try:
        _request_socket.send(b"Req_5")
        resp = _request_socket.recv()
        sys_msg = LusterFileEvaluation_pb2.SystemMessage()
        sys_msg.ParseFromString(resp)
        return sys_msg.systemStatus, sys_msg.msg
    except zmq.ZMQError:
        return -1, "Stop capturing request failed."

def StartEvaluation(indicators, path, ip):
    global _request_socket
    if _request_socket is None:
        _req_connect(ip)

    param = LusterFileEvaluation_pb2.FileEvaluationParam()
    for ind in indicators:
        param.Indicators.append(ind)
    param.FilePath = path
    data = param.SerializeToString()

    _request_socket.setsockopt(zmq.SNDTIMEO, 2000)
    _request_socket.setsockopt(zmq.RCVTIMEO, 2000)
    try:
        _request_socket.send(b"Req_6", zmq.SNDMORE)
        _request_socket.send(data)
        resp = _request_socket.recv()
        sys_msg = LusterFileEvaluation_pb2.SystemMessage()
        sys_msg.ParseFromString(resp)
        _eval_status["status"] = sys_msg.systemStatus
        _eval_status["msg"] = sys_msg.msg
        return True
    except zmq.ZMQError:
        _eval_status["status"] = EvalStatus.ERROR
        _eval_status["msg"] = "Start evaluation request failed."
        return False

def GetEvaluationStatus(ip=None):
    with _eval_lock:
        if _request_socket is None:
            if ip is None:
                return _eval_status
            _req_connect(ip)

        _request_socket.setsockopt(zmq.SNDTIMEO, 2000)
        _request_socket.setsockopt(zmq.RCVTIMEO, 2000)
        try:
            _request_socket.send(b"Req_7")
            resp = _request_socket.recv()
            sys_msg = LusterFileEvaluation_pb2.SystemMessage()
            sys_msg.ParseFromString(resp)
            _eval_status["status"] = sys_msg.systemStatus
            _eval_status["msg"] = sys_msg.msg

            if _eval_status["status"] == EvalStatus.EVALUATED:
                _fetch_evaluation_result()
        except zmq.ZMQError:
            _eval_status["status"] = EvalStatus.ERROR
            _eval_status["msg"] = "Get evaluation status timeout."

        return _eval_status

def _fetch_evaluation_result():
    _request_socket.setsockopt(zmq.SNDTIMEO, 10000)
    _request_socket.setsockopt(zmq.RCVTIMEO, 10000)
    try:
        _request_socket.send(b"Req_8")
        resp = _request_socket.recv()
    except zmq.ZMQError:
        _eval_status["status"] = EvalStatus.ERROR
        _eval_status["msg"] = "Fetch evaluation result timeout."
        return
    finally:
        _request_socket.setsockopt(zmq.SNDTIMEO, 2000)
        _request_socket.setsockopt(zmq.RCVTIMEO, 2000)

    if len(resp) == 0:
        _eval_status["status"] = EvalStatus.ERROR
        _eval_status["msg"] = "Evaluation result is empty."
        return

    try:
        result_msg = LusterFileEvaluation_pb2.FileEvaluationResult()
        result_msg.ParseFromString(resp)
        _eval_result.clear()
        for ind_name, items in result_msg.EvaluationResult.items():
            item_map = {}
            for item_key, item in items.mapEvaluationResultItem.items():
                item_map[item_key] = {
                    "indicatorName": item.indictorName,
                    "itemName":      item.itemName,
                    "fullName":      item.fullName,
                    "value":         item.Value,
                    "status":        item.status,
                    "lowerLimit":    item.lowerLimit,
                    "upperLimit":    item.upperLimit,
                    "unit":          item.unit,
                }
            _eval_result[ind_name] = item_map
    except Exception as e:
        _eval_status["status"] = EvalStatus.ERROR
        _eval_status["msg"] = f"Parse evaluation result failed: {e}"

def GetEvaluationResult():
    return _eval_result
