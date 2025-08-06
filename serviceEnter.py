#! /usr/bin/env python3

"""
@file :serviceEnter.py
@date :2019/5/5
@author  :lizejiang
"""

from flask import Flask, request, jsonify
import os

import logger
import threading
import time
import configparser

from api.predict import apipredict
from api.preprocessing import apipreprocess
from api.train import apitrain
from Train.train import MLearning, AutoMLearning, password_encryption
from api.train.models import writedbinfo
from werkzeug.contrib.fixers import ProxyFix
#from projects.healthevaluation.generatereport import GenerateReport


log = logger.Logger("debug", use_console=True, first_flag=True)
app = Flask(__name__)

password_encryption()  # 为配置在conf文件中的password加密,供api训练使用

app.register_blueprint(apipredict.apipd)  # api预测路由
app.register_blueprint(apipreprocess.apipp)  # api数据预处理路由
app.register_blueprint(apitrain.apitr)  # api训练路由

tasks = []

lock = threading.Lock()


@app.after_request
def cors(environ):
    environ.headers['Access-Control-Allow-Origin'] = '*'
    environ.headers['Access-Control-Allow-Method'] = '*'
    environ.headers['Access-Control-Allow-Headers'] = 'x-requested-with,content-type'
    return environ


@app.route("/", methods=["GET", "POST"])
def poststart():
    """ 机器学习平台 api """
    log.info('requestMess=>{m}'.format(m=request.json) + '\r\n')

    if len(request.json.keys()) == 1 and 'ask' in request.json.keys() and request.json['ask'] == 'who':
        return jsonify({"answer": "mlp"})

    if request.json and "id" in request.json and "algType" in request.json:
        jdata = request.json
        writedbinfo(jdata)  # 将请求json写入jdata文件, 供api预测使用
        if jdata["algType"] in ["AutoClassification", "AutoCluster", "AutoRegress"]:
            ML = AutoMLearning(jdata)
            ML.AutoMLearning()
            return jsonify(ML.resInfo)
        elif jdata["algType"] == 'HealthEvaluation':
            lock.acquire()  # 有生成和删除图片过程,需要加锁
            ML = GenerateReport(jdata)
            ML.generate_report()
            lock.release()  # 释放锁
            return jsonify(ML.resInfo)
        else:
            ML = MLearning(jdata)
            DBJ_THRE = threading.Thread(target=ML.MLearn())  # 开辟守护进程执行程序, 主线程用来计时, 时间记录在conf.ini文件中
            DBJ_THRE.setDaemon(True)
            DBJ_THRE.start()
            t = 0
            conf = configparser.ConfigParser()
            conf_path = os.path.join(os.path.dirname(__file__), 'conf.ini')
            try:
                conf.read(conf_path)
                max_time = float(conf["AlgTime"].get(jdata["algType"], 10)) * 60
            except ValueError as e:
                log.info("时间设置错误:{}".format(e.args))
                return jsonify({"id": jdata["id"], "status": "failed", "message": "算法服务获取配置失败:获取配置文件失败"})
            except Exception as e:
                log.info("读取配置文件出错:{}".format(e.args))
                return jsonify({"id": jdata["id"], "status": "failed", "message": "算法服务获取配置失败:获取最大计算时间失败"})

            while (t < max_time and ML.wait):
                time.sleep(1)
                t += 1
            log.info('returnMess=>{m}'.format(m=ML.resInfo) + '\r\n')
            return jsonify(ML.resInfo)


if __name__ == "__main__":
    app.config['JSON_AS_ASCII'] = False
    app.wsgi_app = ProxyFix(app.wsgi_app)
    app.run(host="0.0.0.0", port="5000", threaded=True)
