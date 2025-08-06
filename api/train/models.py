import os
import configparser
import logger
import base64
import json
from Crypto.Cipher import AES
from sqlserver.sqlserver import SQL

log = logger.Logger("debug", use_console=True)


def init_db():
    model_db_info = getdbinfo()
    sql = SQL(**model_db_info)
    is_exit = sql.check_modelName_isExist()
    if is_exit:
        sql.create_table_model_publish()
        log.info('model_publish表创建成功')
    else:
        log.info('model_publish已存在,无需创建')


def getdbinfo():
    """
    从 conf.ini 中加载配置信息
    :return: 数据库类型 连接串 用户名 密码 地址 端口 数据库
    dbtype dbstr userName passWord host port dataBaseName
    """
    model_db_info = {}
    conf = configparser.ConfigParser()
    conf_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'conf.ini')
    conf.read(conf_path)
    model_db_info['dbType'] = conf['ApiModelDBInfo'].get('dbtype')
    model_db_info['userName'] = conf['ApiModelDBInfo'].get('userName')
    model_db_info['passWord'] = decryption(conf['ApiModelDBInfo'].get('passWord'), '0933910847463829')
    model_db_info['host'] = conf['ApiModelDBInfo'].get('host')
    model_db_info['port'] = conf['ApiModelDBInfo'].get('port')
    model_db_info['dataBaseName'] = conf['ApiModelDBInfo'].get('dataBaseName')
    return model_db_info

def writedbinfo(json_data):
    try:
        conf = configparser.ConfigParser()
        conf_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'conf.ini')
        conf.read(conf_path)
        conf.set('ApiModelDBInfo', "password", json_data["modelDBInfo"]["passWord"])
        conf.set('ApiModelDBInfo', "port", json_data["modelDBInfo"]["port"])
        conf.set('ApiModelDBInfo', "host", json_data["modelDBInfo"]["host"])
        conf.set('ApiModelDBInfo', "dbtype", 'MSSQL' if json_data["modelDBInfo"]["dbType"]=='MSSQLNATIVE' else json_data["modelDBInfo"]["dbType"])
        conf.set('ApiModelDBInfo', "databasename", json_data["modelDBInfo"]["dataBaseName"])
        conf.set('ApiModelDBInfo', "username", json_data["modelDBInfo"]["userName"])
        conf.write(open(conf_path, "w"))
        log.info("modelDBInfo写入文件成功")
    except Exception as e:
        log.warning("modelDBInfo写入文件失败")

def decryption(encrypted_text, key):
    if 'Encrypted ' in encrypted_text:
        aes = AES.new(str.encode(key), AES.MODE_ECB)  # 初始化加密器，本例采用ECB加密模式
        decrypted_text = aes.decrypt(
            base64.decodebytes(bytes(encrypted_text.replace('Encrypted ', ''), encoding='utf8'))).decode("utf8")  # 解密
        decrypted_text = decrypted_text[:-ord(decrypted_text[-1])]  # 去除多余补位
    else:
        decrypted_text = encrypted_text
    return decrypted_text


if __name__ == '__main__':
    init_db()
