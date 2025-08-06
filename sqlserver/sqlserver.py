
import codecs
import decimal
import json as js
import os
import pickle
import time
import base64
import datetime
import traceback
import pandas as pd
import pymysql
from pymysql.cursors import DictCursor
import numpy as np
import cx_Oracle
import pymssql
import traceback
import logger
from Crypto.Cipher import AES

log = logger.Logger("debug",use_console=True)

os.environ["NLS_LANG"] = "AMERICAN_AMERICA.AL32UTF8"
"""oracle字符编码设置"""

class SQL:
    SQL_DICT = {
        "mysql": "mysql+pymysql",
        "mssql": "mssql+pymssql",
        "oracle": "oracle+cx_oracle",
        "mssqlnative":"mssql+pymssql"
    }
    """保存不同种类数据库的连接方法"""

    def __init__(self, **json):
        """
        初始化
        :param host: ip地址
        :param user: 用户名
        :param passwd: 密码
        :param db: 数据库名
        :param dbtype: 数据库类型
        :param port: 端口
        端口可以省略，若不输入端口，则选择数据库的默认端口
        """
        #self.conn = pymssql.connect(host=host, port=port, user=user, password=pwd, database=db, charset="utf8")
        self.host=json["host"]
        self.user=json["userName"]
        self.dbtype=json["dbType"].lower()
        if 'Encrypted ' in json["passWord"]:
            aes = AES.new(str.encode("0933910847463829"), AES.MODE_ECB)  # 初始化加密器
            decrypted_text = aes.decrypt(base64.decodebytes(bytes(str(json["passWord"]).replace('Encrypted ', ''), encoding='utf8'))).decode("utf8")  # 解密
            decrypted_text = decrypted_text[:-ord(decrypted_text[-1])]  # 去除多余补位
            # self.pwd = decrypted_text[:-ord(decrypted_text[-1])]  # 去除多余补位
            self.pwd = decrypted_text
            # self.pwd = base64.b64decode(str(json["passWord"]).replace('Encrypted ', '')).decode("utf-8")
        else:
            self.pwd=json["passWord"]
        # self.pwd=json["passWord"]
        self.db=json["dataBaseName"]
        if self.db[0]=='/' :
            self.db=self.db[1:]
        self.port=json.get("port")
        if self.dbtype not in self.SQL_DICT.keys():
            raise TypeError("wrong database type")
        """检查是否支持输入的数据库类型"""
        if self.port == None:

            if  self.dbtype == "mysql":
                self.port = "3306"
            elif  self.dbtype == "mssql" or self.dbtype== 'mssqlnative':
                self.port = "1433"
            elif  self.dbtype == "oracle":
                self.port = "1521"

    def read_data(self, table, data_cols="all", reviewData="1", check_dateformat=True):
        """
        从数据库中获取数据
        :param table:
        :param data_cols:
        :param reviewData:
        :param check_dateformat: oracle 是否读取时间类型数据
        :return:
        """
        # try:
        #不兼容oracle
        # engine = sqlalchemy.create_engine(self.SQL_DICT[self.dbtype]+"://"+self.user+":"+self.pwd+"@"+self.host+
        #                                 ":"+self.port+"/"+self.db, encoding="utf8")
        # #有文档说这种写法可能出错
        cols_str=''
        if self.dbtype=="mysql":
            db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
            cursor = db.cursor(DictCursor)
            if data_cols == "all":
                columns_sql = "SELECT * FROM `information_schema`.`columns` WHERE `table_name` = '{table}'  and `table_schema` = '{schema}' ".format(table=table, schema=self.db)
                cursor.execute(columns_sql)
                columns = cursor.fetchall()
                data_cols=[x['COLUMN_NAME'] for x in columns]

            # if data_cols != "all":
            for col in data_cols:
                if cols_str=='':
                    cols_str='`'+col+'`'
                else:
                    cols_str=cols_str+',`'+col+'`'

            # else:
            #     cols_str = "*"
            data_sql = "SELECT {col} FROM {table}".format(table=table, col=cols_str)
            # labels_sql = "SELECT {col} FROM {table}".format(table=table, col=labels_cols[0])
            # df = pd.read_sql(features_sql, engine)

            cursor.execute(data_sql)
            # 获取所有记录列表
            data = cursor.fetchall()


            """
            标签列数据库如果是decimal，需要转换成int
            add by lizejiang
            2019年11月5日11:13:37
            """
            # for j in range(len(data_cols)):
            #     for i, val in enumerate(data):
            #         labels = val[data_cols[j]]
            #         if type(labels) == decimal.Decimal:
            #             val[data_cols[j]] = float(labels)
            #             data[i] = val
            """
            end
            """
            if reviewData=="0":
                sql = "DROP TABLE {table}".format(table=table)
                # 执行SQL语句

                cursor.execute(sql)
            db.commit()
            cursor.close()
            db.close()
            if len(data) == 0 :
                raise ValueError("input table is empty")
            data=pd.DataFrame(data)
        elif self.dbtype=="mssql" or self.dbtype== 'mssqlnative':
            db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
            cursor = db.cursor()

            if data_cols == "all":
                data_cols=[]
                sql_get_columns = "select COLUMN_NAME from information_schema.COLUMNS where table_name = '{table}';".format(table=table)
                cursor.execute(sql_get_columns)  # 执行sql_get_columns
                columns = cursor.fetchall()
                data_cols = [x[0] for x in columns]
                # for x in columns:
                #     data_cols.append(x.get("COLUMN_NAME"))

            # if data_cols != "all":
            for col in data_cols:
                if cols_str == '':
                    cols_str = '['+col+']'
                else:
                    cols_str = cols_str+',['+col+']'
            # else:
            #     cols_str = "*"

            data_sql = "SELECT {col} FROM {table}".format(table=table, col=cols_str)

            # labels_sql = "SELECT {col} FROM {table}".format(table=table, col=labels_cols[0])
            # df = pd.read_sql(features_sql, engine)

            # cursor.execute("SELECT * FROM INFORMATION_SCHEMA.columns WHERE TABLE_NAME='iris' ")
            cursor.execute(data_sql)
            # 'SELECT [sepal_lenth],[sepal_width],[petal_lenth],[petal_width] FROM iris'
            # cursor.execute("SELECT petal_lenth FROM iris")
            # 获取所有记录列表
            data = cursor.fetchall()
            if reviewData=="0":
                # sql = "DROP TABLE IF EXISTS {table}".format(table=table)
                sql = "DROP TABLE {table}".format(table=table)# 执行SQL语句
                cursor.execute(sql)
                # 从数据库中获取字段
            db.commit()
            cursor.close()
            db.close()
            if len(data) == 0 :
                raise ValueError("input table is empty")
            data=pd.DataFrame(data)
            data.columns=data_cols

            # array = np.asarray(data, dtype=str)
        elif self.dbtype=="oracle":
            db = cx_Oracle.connect(self.user,self.pwd,self.host+':'+str(self.port)+'/'+self.db)
            # 从数据库中获取字段
            cursor = db.cursor()

            if data_cols == "all":
                # data_cols = self.get_columns_oracle(table)
                # data_cols = []
                sql_get_columns = "select COLUMN_NAME from user_tab_columns where table_name = '{table}'".format(table=table.upper())
                cursor = db.cursor()
                cursor.execute(sql_get_columns)  # 此句报错
                columns = cursor.fetchall()
                data_cols = [x[0] for x in columns]
                # for x in columns:
                #     data_cols.append(x[0])

            for col in data_cols:
                if cols_str=='':
                    cols_str='"'+col.upper()+'"'
                else:
                    cols_str=cols_str+',"'+col.upper()+'"'
            data_sql = "SELECT {col} FROM {table}".format(table=table, col=cols_str)
            # labels_sql = "SELECT {col} FROM {table}".format(table=table, col=labels_cols[0])
            # df = pd.read_sql(features_sql, engine)


            cursor.execute(data_sql)
            # cursor.execute("select * from t_5c612e3e3b586aa22d")
            # 获取所有记录列表
            data = cursor.fetchall()

            # 校验数据是否为cx_Oracle.LOB 和 时间数据类型
            # if check_dateformat:
            #     for i in range(0, len(data)):
            #         for j in range(0, len(data[i])):
            #             if isinstance(data[i][j], cx_Oracle.LOB):
            #                 raise Exception("暂不支持cx_Oracle.LOB数据类型")
            #             if isinstance(data[i][j], datetime.datetime):
            #                 raise Exception("暂不支持时间数据类型")

            if reviewData=="0":
                sql = "DROP TABLE {table}".format(table=table)
                # 执行SQL语句
                cursor.execute(sql)
            db.commit()
            cursor.close()
            db.close()
            if len(data) == 0 :
                raise ValueError("input table is empty")

            data=pd.DataFrame(data)
            data.columns=data_cols

        for i in data_cols:
            for j in data[i]:
                if type(j)==decimal.Decimal:
                    data[i]=pd.DataFrame(np.asarray(data[i], dtype=float))
                break

        return data
        # except Exception as e:
        #     t = str(type(e))
        #     t = t.split("'")[-2]
        #     e = str(e).replace('"', "'")
        #     raise ValueError('failed,{t}: {e}'.format(t=t, e=e))

    """
    yang cheng cheng
    """
    # def get_columns_oracle(self, table):
    #     try:
    #         db = cx_Oracle.connect(self.user, self.pwd, self.host + ':' + str(self.port) + '/' + self.db)
    #         data_cols = []
    #         sql_get_columns = "select COLUMN_NAME from user_tab_columns where table_name = '{table}'".format(
    #             table=table.upper())
    #         cursor = db.cursor()
    #         cursor.execute(sql_get_columns)  # 此句报错
    #         columns = cursor.fetchall()
    #         for x in columns:
    #             data_cols.append(x[0])
    #         cursor.close()
    #         db.close()
    #         return data_cols
    #     except Exception as e:
    #         print("从oracle数据库中获取字段名出错", e)
    """
    end
    """
    def write_model(self, json, importantce, model_file, pmml=True, path=False):
        """
        写入模型记录表,一次只写一个模型
        :param json：传入的json指令
        :return:
        此函数可进行完善
        """
        try:
            #查询入参是否包含"dataDBInfo"
            if self.dbtype=="mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")

                createTime = time.strftime("%Y%m%d%H%M%S", time.localtime())
                modelId=json["modelId"]
                for k,v in importantce.items():
                    importantce[k]=float(v)
                if json["algType"] == "AutoClassification" or json["algType"] == "AutoRegress" or json['algType'] == 'AutoCluster':
                    feature_info = js.dumps(json["best_params"])
                else:
                    feature_info = js.dumps(importantce)
                # feature_info = js.dumps(importantce)
                request_para = js.dumps(json, ensure_ascii=False)
                if path:
                    write_sql = "INSERT INTO {table} (model_id,model_pkl,create_time,feature_info,request_para) values (%s, %s, %s, %s, %s)".format(table="model_info")
                    model=pickle.dumps(model_file)

                elif pmml: # 如果存在模型有pmml,则将pmml与pkl同时存进数据库
                    write_sql = "INSERT INTO {table} (model_id,model_pmml,create_time,feature_info,request_para) values (%s, %s, %s, %s, %s)".format(table="model_info")
                    file = codecs.open(model_file,"r","utf-8")
                    model = file.read()
                    file.close()

                else:
                    write_sql = "INSERT INTO {table} (model_id,model_pkl,create_time,feature_info,request_para) values (%s, %s, %s, %s, %s)".format(table="model_info")
                    model=pickle.dumps(model_file)
                    # model=str(model)

                cursor = db.cursor()
                cursor.execute("SET NAMES UTF8")
                cursor.execute("DELETE FROM  {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                cursor.execute(write_sql, (modelId, model, createTime, feature_info, request_para))
                # cursor.execute("SELECT * FROM {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                # model =cursor.fetchall()
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype=="mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                createTime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                modelId=json["modelId"]
                for k,v in importantce.items():
                    importantce[k]=float(v)
                if json["algType"] == "AutoClassification":
                    feature_info = js.dumps(json["best_params"])
                else:
                    feature_info = js.dumps(importantce)
                # feature_info = js.dumps(importantce)
                request_para = js.dumps(json, ensure_ascii=False)
                if path:
                    write_sql = "INSERT INTO {table} (model_id,model_pkl,create_time,feature_info,request_para) values (%s, %s, %s, %s, %s)".format(table="model_info")
                    model = pickle.dumps(model_file)
                elif pmml:
                    write_sql = "INSERT INTO {table} (model_id,model_pmml,create_time,feature_info,request_para) values (%s, %s, %s, %s, %s)".format(table="model_info")
                    file = codecs.open(model_file,"r","utf-8")
                    model = file.read()
                    file.close()
                else:
                    write_sql = "INSERT INTO {table} (model_id,model_pkl,create_time,feature_info,request_para) values (%s, %s, %s, %s, %s)".format(table="model_info")
                    model=pickle.dumps(model_file)
                    # model=str(model)
                cursor = db.cursor()
                cursor.execute("DELETE FROM  {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                cursor.execute(write_sql, (modelId, model, createTime, feature_info, request_para))
                # cursor.execute("SELECT * FROM {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                # model =cursor.fetchall()
                db.commit()
                cursor.close()
                db.close()
            elif self.dbtype=="oracle":
                # if  self.user=="sys":
                #     db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db,mode=cx_Oracle.SYSDBA)
                # else:
                db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db)


                createTime = time.strftime("%Y%m%d%H%M%S", time.localtime())
                modelId=json["modelId"]
                for k,v in importantce.items():
                    importantce[k]=float(v)
                if json["algType"] == "AutoClassification":
                    feature_info = js.dumps(json["best_params"])
                else:
                    feature_info = js.dumps(importantce)
                # feature_info = js.dumps(importantce)
                request_para = js.dumps(json, ensure_ascii=False)
                if path:
                    write_sql = "INSERT INTO {table} (model_id,model_pkl,create_time,feature_info,request_para) values (:1, :2, to_date(:3,'yyyymmddhh24miss'), :4, :5)".format(table="model_info")
                    model=pickle.dumps(model_file)

                elif pmml:

                    write_sql = "INSERT INTO {table} (model_id,model_pmml,create_time,feature_info,request_para) values (:1, :2, to_date(:3,'yyyymmddhh24miss'), :4, :5)".format(table="model_info")
                    file = codecs.open(model_file,"r","utf-8")
                    model = file.read()
                    file.close()


                else:
                    write_sql = "INSERT INTO {table} (model_id,model_pkl,create_time,feature_info,request_para) values (:1, :2, to_date(:3,'yyyymmddhh24miss'), :4, :5)".format(table="model_info")
                    model=pickle.dumps(model_file)
                    # model=str(model)
                cursor = db.cursor()

                # cursor.execute("SET NAMES UTF8")
                cursor.execute("DELETE FROM  {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                cursor.execute(write_sql, (modelId, model, createTime, feature_info, request_para))
                # cursor.execute("SELECT * FROM {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                # model =cursor.fetchall()
                db.commit()
                cursor.close()
                db.close()

            return "success"
        except Exception as e:
            return "Error:模型保存失败"

    def handle_null(self, predict):
        """
        将二维元组中的'nan'替换为None, 能够存储进数据库中
        :param predict: tuple (('1.0', 'nan', 'nan', 'nan', 'nan', 'Iris-setosa', '0'),...)
        :return: tuple (('1.0', None, None, None, None, 'Iris-setosa', '0'),...)
        """
        write_data = list()
        for x in predict:
            tmp = list(x)
            for i in range(0, len(tmp)):
                if tmp[i] == 'nan':
                    tmp[i] = 0
            write_data.append(tuple(tmp))
        return tuple(write_data)

    def writemany_predict_result(self, table, predict,standardzing=None):
        """
        将 predict 中的数据写入表 table：
        会尝试将缺失值填充为0
        写入之前会检查table中的字段是否与predict中的列名匹配
        如果不匹配,则对table进行alter操作，增加相关列
        :param table:
        :param predict:
        :param standardzing:标准化处理需要改变字段类型
        :return: 结果信息json
        """
        try:
            try:
                predict = predict.fillna(0)
            except Exception as e:
                pass
            predict_columns = predict.columns
            # 数据类型转换
            for i in predict:
                for j in predict[i]:
                    if type(j) == float:
                        predict[i] = pd.DataFrame(np.asarray(predict[i], dtype=decimal.Decimal))
                    if type(j) == pd._libs.tslibs.timestamps.Timestamp:
                        predict[i] = pd.DataFrame(np.asarray(predict[i], dtype=str))
                    break

            if self.dbtype=="mysql":

                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                # data_cols=data_cols.extend(["rowFlag","predictionResult"])
                data_cols=predict.columns
                predict=tuple(map(tuple, predict.values))
                cols_str=''
                s_str=''
                for col in data_cols:
                    if cols_str=='':
                        cols_str='`'+col+'`'
                        s_str='%s'
                    else:
                        cols_str=cols_str+',`'+col+'`'
                        s_str=s_str+',%s'
                truncate_sql = "truncate table {table}".format(table=table)
                columns_sql = "SELECT * FROM `information_schema`.`columns` WHERE `table_name` = '{table}' AND TABLE_SCHEMA = '{table_schema}'".format(table=table, table_schema=self.db)
                write_sql = "INSERT INTO {table} ({cols_str}) values ({s_str})".format(table=table,cols_str=cols_str,s_str=s_str)
                cursor = db.cursor(DictCursor)
                cursor.execute("SET NAMES UTF8")
                cursor.execute(truncate_sql)
                if standardzing is not None:
                    alter_type="alter table {table} modify column {standardzing} float(50)".format(table=table,standardzing=standardzing)
                    cursor.execute(alter_type)
                cursor.execute(columns_sql)
                columns = cursor.fetchall()
                COLUMN_NAME=[x['COLUMN_NAME'] for x in columns]
                for i in data_cols:
                    if i not in COLUMN_NAME:
                        alter_sql='alter table {table} add `{colume}` text'.format(table=table,colume=i)
                        cursor.execute(alter_sql)

                cursor.executemany(write_sql,predict)
                # for k in range(predict.shape[0]):
                #     sql_write_predict="SET predictionResult='{predict_k}' WHERE rowFlag={k}".format(predict_k=predict[k],k=k)
                #     cursor.execute(write_sql+" "+sql_write_predict)
                # cursor.execute("UPDATE t_b445ccad605d9b2aa0 SET predictionResult='Irissetosa' WHERE rowFlag=0")

                # cursor.execute("SELECT * FROM {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                # model =cursor.fetchall()
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype=="mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                # predict['predictionResult']=predict['predictionResult'].astype(str)
                for x in predict.columns:
                    predict[x]=predict[x].astype(str)
                data_cols = predict.columns
                predict=tuple(map(tuple, predict.values))
                cols_str=''
                s_str=''
                for col in data_cols:
                    if cols_str=='':
                        cols_str='['+col+']'
                        s_str='%s'
                    else:
                        cols_str=cols_str+',['+col+']'
                        s_str=s_str+',%s'
                truncate_sql = "truncate table {table}".format(table=table)
                columns_sql = "Select Name FROM SysColumns Where id=Object_Id('{table}');".format(table=table)
                write_sql = "INSERT INTO {table} ({cols_str}) values ({s_str})".format(
                    table=table,
                    cols_str=cols_str,
                    s_str=s_str
                )
                cursor = db.cursor()
                cursor.execute(truncate_sql)
                if standardzing is not None:
                    alter_type="alter table {table} alter column {standardzing} float(50)".format(table=table,standardzing=standardzing)
                    cursor.execute(alter_type)
                if len(predict_columns) == 1:
                    altertype_sql = 'alter table {} alter column {} {};'.format(table, predict_columns[0], 'varchar(32)')
                    cursor.execute(altertype_sql)
                cursor.execute(columns_sql)
                columns = cursor.fetchall()
                COLUMN_NAME = [x[0] for x in columns]

                for i in [x[1:-1] for x in cols_str.split(",")]:
                    if i not in COLUMN_NAME:
                        alter_sql = 'alter table {table} add {colume} text'.format(table=table, colume=i)
                        cursor.execute(alter_sql)

                predict = self.handle_null(predict)
                cursor.executemany(write_sql, predict)
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype=="oracle":

                # if  self.user=="sys":
                #     db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db,mode=cx_Oracle.SYSDBA)
                # else:
                db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db)
                data_cols=predict.columns
                predict=list(map(tuple, predict.values))
                cols_str=''
                s_str=''
                for col in data_cols:
                    if cols_str=='':
                        cols_str='"'+col.upper()+'"'
                        n=1
                        s_str=':'+str(n)
                    else:
                        cols_str=cols_str+',"'+col.upper()+'"'
                        n=n+1
                        s_str=s_str+', :'+str(n)


                truncate_sql = "truncate table {table}".format(table=table)
                columns_sql = "select COLUMN_NAME from user_tab_columns where table_name = '{table}'".format(table=table.upper())
                write_sql = "INSERT INTO {table} ({cols_str}) values ({s_str})".format(table=table, cols_str=cols_str,s_str=s_str)
                cursor = db.cursor()
                cursor.execute(truncate_sql)
                if standardzing is not None:
                    alter_type="alter table {table} modify ({standardzing}  NUMBER (38,10))".format(table=table,standardzing=standardzing.upper())
                    cursor.execute(alter_type)
                cursor.execute(columns_sql)
                columns = cursor.fetchall()
                COLUMN_NAME = [x[0] for x in columns]
                for i in [x[1:-1] for x in cols_str.split(",")]:
                    if i not in COLUMN_NAME:
                        alter_sql = 'alter table {table} add {colume} CLOB'.format(table=table, colume=i)
                        cursor.execute(alter_sql)

                cursor.executemany(write_sql, predict)

                # write_sql = "UPDATE {table}".format(table=table)
                # # model=str(model)
                # cursor = db.cursor()
                # for k in predict:
                #     sql_write_predict="SET predictionResult='{predict_k}' WHERE rowFlag={k}".format(predict_k=predict[k],k=k)
                #     cursor.execute(write_sql+" "+sql_write_predict)

                db.commit()
                cursor.close()
                db.close()
            return {"status": "success"}
        except Exception as e:
            cursor.close()
            db.close()
            traceback.print_exc()
            return {"status": "failed", "message": "Error:数据保存失败"}


    def writemany_predict_result2(self,table,predict):
        """
        此函数专门为多变量LSTM而写
        将 predict 中的数据写入表 table，同时去掉table中的空值列，
        只保留predict数据集中的预测值相关列
        :param table:
        :param predict:
        :return: 结果信息json
        """
        try:

            # 数据类型转换
            for i in predict:
                for j in predict[i]:
                    if type(j) == float:
                        predict[i] = pd.DataFrame(np.asarray(predict[i], dtype=decimal.Decimal))
                    if type(j) == pd._libs.tslibs.timestamps.Timestamp:
                        predict[i] = pd.DataFrame(np.asarray(predict[i], dtype=str))
                    break

            if self.dbtype=="mysql":

                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                # data_cols=data_cols.extend(["rowFlag","predictionResult"])
                data_cols=predict.columns
                predict=tuple(map(tuple, predict.values))
                cols_str=''
                s_str=''
                for col in data_cols:
                    if cols_str=='':
                        cols_str='`'+col+'`'
                        s_str='%s'
                    else:
                        cols_str=cols_str+',`'+col+'`'
                        s_str=s_str+',%s'
                truncate_sql = "truncate table {table}".format(table=table)
                columns_sql = "SELECT * FROM `information_schema`.`columns` WHERE `table_name` = '{table}' AND TABLE_SCHEMA = '{table_schema}'".format(table=table, table_schema=self.db)
                write_sql = "INSERT INTO {table} ({cols_str}) values ({s_str})".format(table=table,cols_str=cols_str,s_str=s_str)
                cursor = db.cursor(DictCursor)
                cursor.execute("SET NAMES UTF8")
                cursor.execute(truncate_sql)
                cursor.execute(columns_sql)
                columns = cursor.fetchall()
                COLUMN_NAME=[x['COLUMN_NAME'] for x in columns]

                for i in data_cols:
                    if i not in COLUMN_NAME:
                        alter_sql='alter table {table} add `{colume}` text'.format(table=table,colume=i)
                        cursor.execute(alter_sql)

                for i in COLUMN_NAME:
                    drop_column_sql='alter table {table} drop column {colume}'.format(table=table,colume=i)
                    cursor.execute(drop_column_sql)

                cursor.executemany(write_sql,predict)


                # for k in range(predict.shape[0]):
                #     sql_write_predict="SET predictionResult='{predict_k}' WHERE rowFlag={k}".format(predict_k=predict[k],k=k)
                #     cursor.execute(write_sql+" "+sql_write_predict)
                # cursor.execute("UPDATE t_b445ccad605d9b2aa0 SET predictionResult='Irissetosa' WHERE rowFlag=0")

                # cursor.execute("SELECT * FROM {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                # model =cursor.fetchall()
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype=="mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                # predict['predictionResult']=predict['predictionResult'].astype(str)
                for x in predict.columns:
                    predict[x]=predict[x].astype(str)
                data_cols = predict.columns
                predict=tuple(map(tuple, predict.values))
                cols_str=''
                s_str=''
                for col in data_cols:
                    if cols_str=='':
                        cols_str='['+col+']'
                        s_str='%s'
                    else:
                        cols_str=cols_str+',['+col+']'
                        s_str=s_str+',%s'
                truncate_sql = "truncate table {table}".format(table=table)
                columns_sql = "Select Name FROM SysColumns Where id=Object_Id('{table}');".format(table=table)
                write_sql = "INSERT INTO {table} ({cols_str}) values ({s_str})".format(
                    table=table,
                    cols_str=cols_str,
                    s_str=s_str
                )
                cursor = db.cursor()
                cursor.execute(truncate_sql)
                cursor.execute(columns_sql)
                columns = cursor.fetchall()
                COLUMN_NAME = [x[0] for x in columns]

                for i in [x[1:-1] for x in cols_str.split(",")]:
                    if i not in COLUMN_NAME:
                        alter_sql = 'alter table {table} add {colume} text'.format(table=table, colume=i)
                        cursor.execute(alter_sql)
                for i in COLUMN_NAME:
                    drop_column_sql='alter table {table} drop column {colume}'.format(table=table, colume=i)
                    cursor.execute(drop_column_sql)
                cursor.executemany(write_sql, predict)
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype=="oracle":

                # if  self.user=="sys":
                #     db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db,mode=cx_Oracle.SYSDBA)
                # else:
                db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db)
                data_cols=predict.columns
                predict=list(map(tuple, predict.values))
                cols_str=''
                s_str=''
                for col in data_cols:
                    if cols_str=='':
                        cols_str='"'+col.upper()+'"'
                        n=1
                        s_str=':'+str(n)
                    else:
                        cols_str=cols_str+',"'+col.upper()+'"'
                        n=n+1
                        s_str=s_str+', :'+str(n)


                truncate_sql = "truncate table {table}".format(table=table)
                columns_sql = "select COLUMN_NAME from user_tab_columns where table_name = '{table}'".format(table=table.upper())
                write_sql = "INSERT INTO {table} ({cols_str}) values ({s_str})".format(table=table, cols_str=cols_str,s_str=s_str)
                cursor = db.cursor()
                cursor.execute(truncate_sql)
                cursor.execute(columns_sql)
                columns = cursor.fetchall()
                COLUMN_NAME = [x[0] for x in columns]
                for i in [x[1:-1] for x in cols_str.split(",")]:
                    if i not in COLUMN_NAME:
                        alter_sql = 'alter table {table} add {colume} varchar(512)'.format(table=table, colume=i)
                        cursor.execute(alter_sql)

                for i in COLUMN_NAME:
                    drop_column_sql='alter table {table} drop column {colume}'.format(table=table,colume=i)
                    cursor.execute(drop_column_sql)

                cursor.executemany(write_sql, predict)

                # write_sql = "UPDATE {table}".format(table=table)
                # # model=str(model)
                # cursor = db.cursor()
                # for k in predict:
                #     sql_write_predict="SET predictionResult='{predict_k}' WHERE rowFlag={k}".format(predict_k=predict[k],k=k)
                #     cursor.execute(write_sql+" "+sql_write_predict)

                db.commit()
                cursor.close()
                db.close()
            return {"status": "success"}
        except Exception as e:
            traceback.print_exc()
            return {"status": "failed", "message": "Error:数据保存失败"}

    def writemany_predict_result(self, table, predict):
        """
        将 predict 中的数据写入表 table：
        会尝试将缺失值填充为0
        写入之前会检查table中的字段是否与predict中的列名匹配
        如果不匹配,则对table进行alter操作，增加相关列
        :param table:
        :param predict:
        :return: 结果信息json
        """
        try:
            try:
                predict = predict.fillna(0)
            except Exception as e:
                pass
            predict_columns = predict.columns
            # 数据类型转换
            for i in predict:
                for j in predict[i]:
                    if type(j) == float:
                        predict[i] = pd.DataFrame(np.asarray(predict[i], dtype=decimal.Decimal))
                    if type(j) == pd._libs.tslibs.timestamps.Timestamp:
                        predict[i] = pd.DataFrame(np.asarray(predict[i], dtype=str))
                    break

            if self.dbtype=="mysql":

                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                # data_cols=data_cols.extend(["rowFlag","predictionResult"])
                data_cols=predict.columns
                predict=tuple(map(tuple, predict.values))
                cols_str=''
                s_str=''
                for col in data_cols:
                    if cols_str=='':
                        cols_str='`'+col+'`'
                        s_str='%s'
                    else:
                        cols_str=cols_str+',`'+col+'`'
                        s_str=s_str+',%s'
                truncate_sql = "truncate table {table}".format(table=table)
                columns_sql = "SELECT * FROM `information_schema`.`columns` WHERE `table_name` = '{table}' AND TABLE_SCHEMA = '{table_schema}'".format(table=table, table_schema=self.db)
                write_sql = "INSERT INTO {table} ({cols_str}) values ({s_str})".format(table=table,cols_str=cols_str,s_str=s_str)
                cursor = db.cursor(DictCursor)
                cursor.execute("SET NAMES UTF8")
                cursor.execute(truncate_sql)
                cursor.execute(columns_sql)
                columns = cursor.fetchall()
                COLUMN_NAME=[x['COLUMN_NAME'] for x in columns]
                for i in data_cols:
                    if i not in COLUMN_NAME:
                        alter_sql='alter table {table} add `{colume}` text'.format(table=table,colume=i)
                        cursor.execute(alter_sql)

                cursor.executemany(write_sql,predict)
                # for k in range(predict.shape[0]):
                #     sql_write_predict="SET predictionResult='{predict_k}' WHERE rowFlag={k}".format(predict_k=predict[k],k=k)
                #     cursor.execute(write_sql+" "+sql_write_predict)
                # cursor.execute("UPDATE t_b445ccad605d9b2aa0 SET predictionResult='Irissetosa' WHERE rowFlag=0")

                # cursor.execute("SELECT * FROM {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                # model =cursor.fetchall()
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype=="mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                # predict['predictionResult']=predict['predictionResult'].astype(str)
                for x in predict.columns:
                    predict[x]=predict[x].astype(str)
                data_cols = predict.columns
                predict=tuple(map(tuple, predict.values))
                cols_str=''
                s_str=''
                for col in data_cols:
                    if cols_str=='':
                        cols_str='['+col+']'
                        s_str='%s'
                    else:
                        cols_str=cols_str+',['+col+']'
                        s_str=s_str+',%s'
                truncate_sql = "truncate table {table}".format(table=table)
                columns_sql = "Select Name FROM SysColumns Where id=Object_Id('{table}');".format(table=table)
                write_sql = "INSERT INTO {table} ({cols_str}) values ({s_str})".format(
                    table=table,
                    cols_str=cols_str,
                    s_str=s_str
                )
                cursor = db.cursor()
                cursor.execute(truncate_sql)
                if len(predict_columns) == 1:
                    altertype_sql = 'alter table {} alter column {} {};'.format(table, predict_columns[0], 'varchar(32)')
                    cursor.execute(altertype_sql)
                cursor.execute(columns_sql)
                columns = cursor.fetchall()
                COLUMN_NAME = [x[0] for x in columns]

                for i in [x[1:-1] for x in cols_str.split(",")]:
                    if i not in COLUMN_NAME:
                        alter_sql = 'alter table {table} add {colume} text'.format(table=table, colume=i)
                        cursor.execute(alter_sql)

                predict = self.handle_null(predict)
                cursor.executemany(write_sql, predict)
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype=="oracle":

                # if  self.user=="sys":
                #     db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db,mode=cx_Oracle.SYSDBA)
                # else:
                db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db)
                data_cols=predict.columns
                predict=list(map(tuple, predict.values))
                cols_str=''
                s_str=''
                for col in data_cols:
                    if cols_str=='':
                        cols_str='"'+col.upper()+'"'
                        n=1
                        s_str=':'+str(n)
                    else:
                        cols_str=cols_str+',"'+col.upper()+'"'
                        n=n+1
                        s_str=s_str+', :'+str(n)


                truncate_sql = "truncate table {table}".format(table=table)
                columns_sql = "select COLUMN_NAME from user_tab_columns where table_name = '{table}'".format(table=table.upper())
                write_sql = "INSERT INTO {table} ({cols_str}) values ({s_str})".format(table=table, cols_str=cols_str,s_str=s_str)
                cursor = db.cursor()
                cursor.execute(truncate_sql)
                cursor.execute(columns_sql)
                columns = cursor.fetchall()
                COLUMN_NAME = [x[0] for x in columns]
                for i in [x[1:-1] for x in cols_str.split(",")]:
                    if i not in COLUMN_NAME:
                        alter_sql = 'alter table {table} add {colume} CLOB'.format(table=table, colume=i)
                        cursor.execute(alter_sql)

                cursor.executemany(write_sql, predict)

                # write_sql = "UPDATE {table}".format(table=table)
                # # model=str(model)
                # cursor = db.cursor()
                # for k in predict:
                #     sql_write_predict="SET predictionResult='{predict_k}' WHERE rowFlag={k}".format(predict_k=predict[k],k=k)
                #     cursor.execute(write_sql+" "+sql_write_predict)

                db.commit()
                cursor.close()
                db.close()
            return {"status": "success"}
        except Exception as e:
            cursor.close()
            db.close()
            traceback.print_exc()
            return {"status": "failed", "message": "Error:数据保存失败"}




    def write_predict_result(self,table,predict):
        """
        写入模型记录表
        :param json：传入的json指令
        :return:
        此函数可进行完善
        """
        try:

            #查询入参是否包含"dataDBInfo"
            if self.dbtype=="mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")

                write_sql = "UPDATE {table}".format(table=table)
                cursor = db.cursor()

                cursor.execute("SET NAMES UTF8")

                for k in range(predict.shape[0]):
                    sql_write_predict="SET predictionResult='{predict_k}' WHERE rowFlag={k}".format(predict_k=predict[k],k=k)
                    cursor.execute(write_sql+" "+sql_write_predict)

                # cursor.execute("SELECT * FROM {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                # model =cursor.fetchall()
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype=="mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")

                write_sql = "UPDATE {table}".format(table=table)
                # model=str(model)
                cursor = db.cursor()
                for k in predict:
                    sql_write_predict="SET predictionResult='{predict_k}' WHERE rowFlag={k}".format(predict_k=predict[k],k=k)
                    cursor.execute(write_sql+" "+sql_write_predict)
                # cursor.execute('UPDATE t_5b1dbe2ea0da7d5df3 SET predictionResult=1 WHERE rowFlag=1')

                # cursor.execute("SELECT * FROM {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                # model =cursor.fetchall()
                db.commit()
                cursor.close()
                db.close()
            elif self.dbtype=="oracle":
                # if  self.user=="sys":
                #     db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db,mode=cx_Oracle.SYSDBA)
                # else:
                db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db)
                write_sql = "UPDATE {table}".format(table=table)
                # model=str(model)
                cursor = db.cursor()
                for k in predict:
                    sql_write_predict="SET predictionResult='{predict_k}' WHERE rowFlag={k}".format(predict_k=predict[k],k=k)
                    cursor.execute(write_sql+" "+sql_write_predict)
                db.commit()
                cursor.close()
                db.close()
            return "success"
        except Exception as e:
            return "Error:模型保存失败"

    def read_feature_info(self, modelId, model_path=False):
        """
        从模型中读取feature_info，用于在预测方法中输出指标重要性
        :param json：传入的json指令
        :return:
        此函数可进行完善
        """
        if '-' in modelId:
            table_name = 'model_publish'
            id_flag = 'id'
        else:
            table_name = 'model_info'
            id_flag = 'model_id'
        try:
            # 查询入参是否包含"dataDBInfo"
            if self.dbtype == "mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd,
                                     database=self.db, charset="utf8")
                if model_path:
                    sql_read = "SELECT feature_info FROM {table}  WHERE {id_flag}='{modelId}'".format(table=table_name,
                                                                                                      id_flag=id_flag,
                                                                                                      modelId=modelId)
                else:
                    sql_read = "SELECT feature_info FROM {table}  WHERE {id_flag}='{modelId}'".format(table=table_name,
                                                                                                      id_flag=id_flag,
                                                                                                      modelId=modelId)

                cursor = db.cursor(DictCursor)
                cursor.execute("SET NAMES UTF8")
                cursor.execute(sql_read)

                feature_info_dict = cursor.fetchall()
                feature_info = feature_info_dict[0].get("feature_info")

                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "mssql" or self.dbtype == 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd,
                                     database=self.db, charset="utf8")

                if model_path:
                    sql_read = "SELECT feature_info FROM {table}  WHERE {id_flag}='{modelId}'".format(table=table_name,
                                                                                                      id_flag=id_flag,
                                                                                                      modelId=modelId)
                else:
                    sql_read = "SELECT feature_info FROM {table}  WHERE {id_flag}='{modelId}'".format(table=table_name,
                                                                                                      id_flag=id_flag,
                                                                                                      modelId=modelId)

                cursor = db.cursor()
                cursor.execute(sql_read)

                feature_info_dict = cursor.fetchall()
                feature_info = feature_info_dict[0][0]

                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "oracle":
                # if  self.user=="sys":
                #     db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db,mode=cx_Oracle.SYSDBA)
                # else:
                db = cx_Oracle.connect(self.user, self.pwd, self.host + ':' + str(self.port) + '/' + self.db)
                if model_path:
                    sql_read = "SELECT feature_info FROM {table}  WHERE {id_flag}='{modelId}'".format(table=table_name,
                                                                                                      id_flag=id_flag,
                                                                                                      modelId=modelId)
                else:
                    sql_read = "SELECT feature_info FROM {table}  WHERE {id_flag}='{modelId}'".format(table=table_name,
                                                                                                      id_flag=id_flag,
                                                                                                      modelId=modelId)

                cursor = db.cursor()
                cursor.execute(sql_read)

                feature_info_dict = cursor.fetchall()
                feature_info = feature_info_dict[0][0].read()

                db.commit()
                cursor.close()
                db.close()
            return feature_info
        except Exception as e:
            return "Error: unable to read feature info data"



    def read_model(self,modelId,model_path=False):
        """
        写入模型记录表
        :param json：传入的json指令
        :return:
        此函数可进行完善
        """
        if '-' in modelId:
            table_name = 'model_publish'
            id_flag = 'id'
        else:
            table_name = 'model_info'
            id_flag = 'model_id'
        try:
            #查询入参是否包含"dataDBInfo"
            if self.dbtype=="mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                if model_path:
                    sql_read ="SELECT model_pkl FROM {table}  WHERE {id_flag}='{modelId}'".format(table=table_name,id_flag=id_flag,modelId=modelId)
                else:
                    sql_read = "SELECT model_pkl FROM {table}  WHERE {id_flag}='{modelId}'".format(table=table_name,id_flag=id_flag,modelId=modelId)

                # model=pickle.dumps(model_file)
                # model=str(model)
                cursor = db.cursor(DictCursor)

                cursor.execute("SET NAMES UTF8")
                # cursor.execute("SET NAMES UTF8")
                # cursor.execute("DELETE FROM  {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                cursor.execute(sql_read)

                model_dict =cursor.fetchall()
                if model_path:
                    model=model_dict[0].get("model_pkl")
                else:
                    model=model_dict[0].get("model_pkl")
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype=="mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")

                if model_path:
                    sql_read ="SELECT model_pkl FROM {table}  WHERE {id_flag}='{modelId}'".format(table=table_name,id_flag=id_flag,modelId=modelId)
                else:
                    sql_read = "SELECT model_pkl FROM {table}  WHERE {id_flag}='{modelId}'".format(table=table_name,id_flag=id_flag,modelId=modelId)

                # model=pickle.dumps(model_file)
                # model=str(model)
                cursor = db.cursor()
                # cursor.execute("SET NAMES UTF8")
                # cursor.execute("DELETE FROM  {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                cursor.execute(sql_read)

                model_dict =cursor.fetchall()
                if model_path:
                    model=model_dict[0][0]
                else:
                    model=model_dict[0][0]
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype=="oracle":
                # if  self.user=="sys":
                #     db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db,mode=cx_Oracle.SYSDBA)
                # else:
                db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db)
                if model_path:
                    sql_read ="SELECT model_pkl FROM {table}  WHERE {id_flag}='{modelId}'".format(table=table_name,id_flag=id_flag,modelId=modelId)
                else:
                    sql_read = "SELECT model_pkl FROM {table}  WHERE {id_flag}='{modelId}'".format(table=table_name,id_flag=id_flag,modelId=modelId)

                # model=pickle.dumps(model_file)
                # model=str(model)
                cursor = db.cursor()
                # cursor.execute("DELETE FROM  {table} WHERE model_id='{modelId}'".format(table=table_name,modelId=modelId))
                cursor.execute(sql_read)

                # cursor.execute("SELECT model_pmml FROM model_info  WHERE model_id='m_ed2b7438e1456ddd79f685d597cd71b0'")
                model_dict =cursor.fetchall()
                if model_path:
                    model=model_dict[0][0].read()
                else:
                    model=model_dict[0][0].read()
                db.commit()
                cursor.close()
                db.close()
            return model
        except Exception as e:
            return "Error: unable to read model data"

    def write_scorer(self, scorerID, content):
        """
        向表scorerInfo中写入数据
        :param scorerID:
        :param content:
        :return:
        """
        try:
            # 查询入参是否包含"dataDBInfo"
            if self.dbtype == "mysql":
                db = pymysql.connect(
                    host=self.host,
                    port=int(self.port),
                    user=self.user,
                    password=self.pwd,
                    database=self.db,
                    charset="utf8"
                )

                write_sql = "INSERT INTO {table} (scorerID, scorerconfusionmatrix) " \
                            "values (%s, %s)".format(table="scorer_info")

                cursor = db.cursor()
                cursor.execute("SET NAMES UTF8")
                cursor.execute(
                    "DELETE FROM  {table} WHERE scorerID='{scorerID}'".format(table="scorer_info", scorerID=scorerID)
                )
                cursor.execute(write_sql, (scorerID, content))

                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(
                    host=self.host,
                    port=int(self.port),
                    user=self.user,
                    password=self.pwd,
                    database=self.db,
                    charset="utf8"
                )

                write_sql = "INSERT INTO {table} (scorerID, scorerconfusionmatrix) " \
                            "values (%s, %s)".format(table="scorer_info")

                cursor = db.cursor()
                cursor.execute(
                    "DELETE FROM  {table} WHERE scorerID='{scorerID}'".format(table="scorer_info", scorerID=scorerID))
                cursor.execute(write_sql, (scorerID, content)
                               )

                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "oracle":
                db = cx_Oracle.connect(
                    self.user,
                    self.pwd,
                    self.host + ':' + str(self.port) + '/' + self.db
                )

                write_sql = "INSERT INTO {table} (scorerID, scorerconfusionmatrix) " \
                            "values (:1, :2)".format(table="scorer_info")

                cursor = db.cursor()
                cursor.execute("DELETE FROM  {table} WHERE scorerID='{scorerID}'".format(table="scorer_info", scorerID=scorerID))
                cursor.execute(write_sql, (scorerID, content))

                db.commit()
                cursor.close()
                db.close()
            return "success"
        except Exception as e:
            traceback.print_exc()
            return "Error:结果写入数据库失败"

    def write_all_model(self, json, importantce, model_pmml=None, model_pkl=None, model_h5=None, pmml=True, path=False):
        """
        写入模型记录表，对于pmml模型，同时向数据库中写入pmml和pkl模型
        :param json：传入的json指令
        :param path: 是否向数据库中写入文件路径
        :return:
        此函数可进行完善
        """
        try:
            # 查询入参是否包含"dataDBInfo"
            if self.dbtype == "mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd,
                                     database=self.db, charset="utf8")

                createTime = time.strftime("%Y%m%d%H%M%S", time.localtime())
                modelId=json["modelId"]
                # modelId = json["algsParameters"][json["alg"]]["modelId"]
                for k, v in importantce.items():
                    importantce[k] = v.astype(np.float64)
                if json["algType"] == "AutoClassification" or json["algType"] == "AutoRegress" or json['algType'] == 'AutoCluster':
                    feature_info = js.dumps(json["best_params"])
                else:
                    feature_info = js.dumps(importantce)
                request_para = js.dumps(json, ensure_ascii=False)
                if path:
                    write_sql = "INSERT INTO {table} (model_id,model_pkl,create_time,feature_info,request_para) values (%s,_binary %s, %s, %s, %s)".format(
                        table="model_info")
                    model = model_h5
                elif pmml:  # 如果存在模型有pmml,则将pmml与pkl同时存进数据库
                    write_sql = \
                        "INSERT INTO {table} " \
                        "(model_id,model_pmml,model_pkl,create_time,feature_info,request_para) values " \
                        "(%s, %s,_binary %s, %s,%s, %s)".format(
                            table="model_info")

                    file = codecs.open(model_pmml, "r", "utf-8")
                    model_pmml = file.read()
                    file.close()
                    model_pkl = pickle.dumps(model_pkl)
                else:
                    write_sql = "INSERT INTO {table} (model_id, model_pkl,create_time,feature_info,request_para) values (%s,_binary %s, %s, %s, %s)".format(
                        table="model_info")
                    model = pickle.dumps(model_pkl)
                    # model=str(model)
                cursor = db.cursor()
                cursor.execute("SET NAMES UTF8")
                cursor.execute(
                    "DELETE FROM  {table} WHERE model_id='{modelId}'".format(table="model_info", modelId=modelId))
                if not pmml:
                    cursor.execute(write_sql, (modelId, model, createTime, feature_info, request_para))
                    log.info("pkl模型写入成功")
                else:
                    cursor.execute(write_sql, (modelId, model_pmml, model_pkl, createTime, feature_info, request_para))
                    log.info("pmml模型和pkl模型写入数据库成功")
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd,
                                     database=self.db, charset="utf8")
                createTime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                modelId=json["modelId"]
                # modelId = json["algsParameters"][json["alg"]]["modelId"]
                for k, v in importantce.items():
                    importantce[k] = v.astype(np.float64)
                if json["algType"] == "AutoClassification" or json["algType"] == "AutoRegress" or json['algType'] == 'AutoCluster':
                    feature_info = js.dumps(json["best_params"])
                else:
                    feature_info = js.dumps(importantce)
                request_para = js.dumps(json, ensure_ascii=False)
                if path:
                    write_sql = "INSERT INTO {table} (model_id,model_pkl,create_time,feature_info,request_para) values (%s, %s, %s, %s, %s)".format(
                        table="model_info")
                    model = model_h5

                elif pmml:
                    write_sql = "INSERT INTO {table} (model_id, model_pmml, model_pkl,create_time,feature_info,request_para) " \
                                "values (%s, %s, %s, %s, %s, %s)".format(
                        table="model_info")
                    file = codecs.open(model_pmml, "r", "utf-8")
                    model_pmml = file.read()
                    file.close()
                    model_pkl = pickle.dumps(model_pkl)

                else:
                    write_sql = "INSERT INTO {table} (model_id,model_pkl,create_time,feature_info,request_para) values (%s, %s, %s, %s, %s)".format(
                        table="model_info")
                    model = pickle.dumps(model_pkl)

                cursor = db.cursor()
                cursor.execute(
                    "DELETE FROM  {table} WHERE model_id='{modelId}'".format(table="model_info", modelId=modelId))
                if not pmml:
                    cursor.execute(write_sql, (modelId, model, createTime, feature_info, request_para))
                else:
                    cursor.execute(write_sql, (modelId, model_pmml, model_pkl, createTime, feature_info, request_para))

                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "oracle":
                db = cx_Oracle.connect(self.user, self.pwd, self.host + ':' + str(self.port) + '/' + self.db)
                createTime = time.strftime("%Y%m%d%H%M%S", time.localtime())
                modelId=json["modelId"]
                # modelId = json["algsParameters"][json["alg"]]["modelId"]
                for k, v in importantce.items():
                    importantce[k] = v.astype(np.float64)
                if json["algType"] == "AutoClassification" or json["algType"] == "AutoRegress" or json['algType'] == 'AutoCluster':
                    feature_info = js.dumps(json["best_params"])
                else:
                    feature_info = js.dumps(importantce)
                request_para = js.dumps(json, ensure_ascii=False)
                if path:
                    write_sql = "INSERT INTO {table} (model_id,model_pkl,create_time,feature_info,request_para) values (:1, :2, to_date(:3,'yyyymmddhh24miss'), :4, :5)".format(
                        table="model_info")
                    model = model_h5

                elif pmml:
                    write_sql = "INSERT INTO {table} (model_id,model_pmml,model_pkl,create_time,feature_info,request_para) values (:1, :2, :3, to_date(:4,'yyyymmddhh24miss'), :5, :6)".format(
                        table="model_info")
                    file = codecs.open(model_pmml, "r", "utf-8")
                    model_pmml = file.read()
                    file.close()
                    model_pkl = pickle.dumps(model_pkl)
                else:
                    write_sql = "INSERT INTO {table} (model_id,model_pkl,create_time, feature_info,request_para) values (:1, :2, to_date(:3,'yyyymmddhh24miss'), :4, :5)".format(
                        table="model_info")
                    model = pickle.dumps(model_pkl)
                cursor = db.cursor()
                cursor.execute(
                    "DELETE FROM  {table} WHERE model_id='{modelId}'".format(table="model_info", modelId=modelId))
                if not pmml:
                    cursor.execute(write_sql, (modelId, model, createTime, feature_info, request_para))
                else:
                    cursor.execute(write_sql, (modelId, model_pmml, model_pkl, createTime, feature_info, request_para))

                db.commit()
                cursor.close()
                db.close()
            return "success"

        except Exception as e:
            traceback.print_exc()
            log.error("模型写入数据库失败")
            return "Error:模型保存失败"

    def drop_table(self, table_name, reviewData=1):
        """
        删除表 table_name
        :param table_name:
        :param reviewData:
        :return:
        """
        try:
            if self.dbtype=="mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                cursor = db.cursor(DictCursor)
                if reviewData=="0":
                    sql = "DROP TABLE {table}".format(table=table_name)
                    cursor.execute(sql)
                db.commit()
                cursor.close()
                db.close()
            elif self.dbtype=="mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                cursor = db.cursor()
                if reviewData=="0":
                    sql = "DROP TABLE {table}".format(table=table_name)# 执行SQL语句
                    cursor.execute(sql)
                db.commit()
                cursor.close()
                db.close()
            elif self.dbtype=="oracle":
                db = cx_Oracle.connect(self.user,self.pwd,self.host+':'+str(self.port)+'/'+self.db)
                cursor = db.cursor()
                if reviewData=="0":
                    sql = "DROP TABLE {table}".format(table=table_name)
                    # 执行SQL语句
                    cursor.execute(sql)
                db.commit()
                cursor.close()
                db.close()
            log.info("删除中间表{}成功".format(table_name))
        except Exception as e:
            if reviewData == 0:
                log.warining("删除中间表{table}失败".format(table_name), traceback.format_exc())

    def create_table(self, table_name, **columns):
        """
        在数据库中创建表
        :param repalce: 1：replace 0：skip
        :return:
        """
        try:
            if self.dbtype == "mysql":
                db = pymysql.connect(
                    host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8"
                )
                key_value = ''
                for k, v in columns.items():
                    key_value = key_value + k + ' ' + v + ','

                sql_create = 'create table {table_name}({key_value});'.format(table_name=table_name, key_value=key_value[:-1])
                cursor = db.cursor(DictCursor)
                cursor.execute(sql_create)
                cursor.close()
                db.commit()
                db.close()

            elif self.dbtype == "mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(
                    host=self.host, port=int(self.port), user=self.user, password=self.pwd,database=self.db, charset="utf8"
                )

                key_value = ''
                for k, v in columns.items():
                    key_value = key_value + k + ' ' + v + ','

                sql_create = 'create table {table_name}({key_value})'.format(
                    table_name=table_name, key_value=key_value[:-1]
                )
                cursor = db.cursor()
                cursor.execute(sql_create)
                cursor.close()
                db.commit()
                db.close()

            elif self.dbtype == "oracle":
                db = cx_Oracle.connect(self.user, self.pwd, self.host + ':' + str(self.port) + '/' + self.db)

                key_value = ''
                for k, v in columns.items():
                    if v == 'datetime':
                        v = 'date'
                    if v == 'varchar(256)':
                        v = 'varchar2(256)'
                    key_value = key_value + k.upper() + ' ' + v.upper() + ','

                sql_create = 'CREATE TABLE {table_name} ({key_value})'.format(
                    table_name=table_name.upper(), key_value=key_value[:-1]
                )
                cursor = db.cursor()
                cursor.execute(sql_create)
                cursor.close()
                db.commit()
                db.close()

            return "success"

        except Exception as e:
            log.error("创建表{table}失败".format(table_name), traceback.format_exc())
            raise Exception("创建表失败")

    def check_exist_table(self, table_name):
        """
        检查数据库中是否存在表 table_name
        :param table_name:
        :return:
        """
        try:
            exist = 0
            if self.dbtype == "mysql":
                db = pymysql.connect(
                    host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8"
                )

                statement = 'select count(*) from information_schema.TABLES t where t.TABLE_SCHEMA ="{}" and t.TABLE_NAME ="{}";'.format(self.db, table_name)
                cursor = db.cursor()
                cursor.execute(statement)
                exist = cursor.fetchall()
                cursor.close()
                db.close()

            elif self.dbtype == "mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(
                    host=self.host, port=int(self.port), user=self.user, password=self.pwd,database=self.db, charset="utf8"
                )

                statement = "select count(*) from sysobjects where id = object_id('{}')".format(table_name)
                cursor = db.cursor()
                cursor.execute(statement)
                exist = cursor.fetchall()
                cursor.close()
                db.close()

            elif self.dbtype == "oracle":
                db = cx_Oracle.connect(self.user, self.pwd, self.host + ':' + str(self.port) + '/' + self.db)
                statement = "select count(*) from user_tables where table_name = '{}'".format(table_name.upper())
                cursor = db.cursor()
                cursor.execute(statement)
                exist = cursor.fetchall()
                cursor.close()
                db.close()

            if exist[0][0] == 0:
                return False
            else:
                return True

        except Exception as e:
            traceback.print_exc()
            log.error('查询失败', traceback.format_exc())
            raise Exception('检查表失败')

    def insert_data(self, table_name, time_placeholder=1, **data):
        """
        table_name 中插入data数据
        :param scorerID:
        :param content:
        :return:
        """
        try:
            # 查询入参是否包含"dataDBInfo"
            if self.dbtype == "mysql":
                db = pymysql.connect(
                    host=self.host,
                    port=int(self.port),
                    user=self.user,
                    password=self.pwd,
                    database=self.db,
                    charset="utf8"
                )

                columns = list(data.keys())
                col_str = ''
                placeholder = ''

                for x in columns:
                    col_str = col_str + x + ','
                    placeholder = placeholder + r'%s' + ','
                col_str = col_str[:-1]
                placeholder = placeholder[:-1]


                write_sql = "INSERT INTO {table} ({col_str}) " \
                            "values ({placeholder})".format(table=table_name, col_str=col_str, placeholder=placeholder)

                cursor = db.cursor()
                cursor.execute(write_sql, tuple([str(x) for x in data.values()]))

                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(
                    host=self.host,
                    port=int(self.port),
                    user=self.user,
                    password=self.pwd,
                    database=self.db,
                    charset="utf8"
                )

                columns = list(data.keys())
                col_str = ''
                placeholder = ''

                for x in columns:
                    col_str = col_str + x + ','
                    placeholder = placeholder + r'%s' + ','
                col_str = col_str[:-1]
                placeholder = placeholder[:-1]

                write_sql = "INSERT INTO {table} ({col_str}) " \
                            "values ({placeholder})".format(table=table_name, col_str=col_str, placeholder=placeholder)

                cursor = db.cursor()
                cursor.execute(write_sql, tuple([str(x) for x in data.values()]))

                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "oracle":
                db = cx_Oracle.connect(self.user,self.pwd,self.host + ':' + str(self.port) + '/' + self.db)
                columns = list(data.keys())

                col_str = ''
                placeholder = ''
                num = 1
                for x in columns:
                    col_str = col_str + x + ','
                    if num == time_placeholder:
                        placeholder = placeholder + r"to_date(:{},'yyyy-mm-dd hh24:mi:ss')".format(num) + ','
                    else:
                        placeholder = placeholder + r':{}'.format(num) + ','
                    num = num + 1

                col_str = col_str[:-1]
                placeholder = placeholder[:-1]

                write_sql = "INSERT INTO {table} ({col_str}) values ({placeholder})".format(table=table_name, col_str=col_str, placeholder=placeholder)

                cursor = db.cursor()
                cursor.execute(write_sql, tuple([str(x) for x in data.values()]))

                db.commit()
                cursor.close()
                db.close()
            return "success"
        except Exception as e:
            traceback.print_exc()
            raise Exception('插入数据失败')

    def check_is_date(self, str):
        """ 检查 str 是否是 时间格式 """
        try:
            datetime.datetime.strptime(str, '%Y-%m-%d %H:%M:%S')
            return True
        except:
            return False
    # api创建预测表
    def createTable(self, newtable, oldtable=None):
        """
        创建预测结果表
        :param newtable：预测结果的表名
        :param table：传入表的表名
        :param json：传入的模型数据源信息
        :return:状态信息
        """
        try:

            if self.dbtype == "mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                cursor = db.cursor(DictCursor)
                cursor.execute("SET NAMES UTF8")
                if oldtable:  # 是否输入了数据
                    create_sql = "create table {new_table} select * from {oldtable}".format(new_table=newtable,oldtable=oldtable)
                    cursor.execute(create_sql)
                else:
                    create_sql = "create table {new_table} (predictionResult varchar(255))".format( new_table=newtable)
                    cursor.execute(create_sql)
                db.commit()
                cursor.close()
                db.close()
            elif self.dbtype == "mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                cursor = db.cursor()
                if oldtable:
                    create_sql = "select * into {new_table} from {oldtable}".format(new_table=newtable, oldtable=oldtable)
                    cursor.execute(create_sql)
                else:
                    create_sql = "create table {new_table} (predictionResult varchar(255))".format(new_table=newtable)
                    cursor.execute(create_sql)
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "oracle":
                db = cx_Oracle.connect(self.user, self.pwd, self.host + ':' + str(self.port) + '/' + self.db)
                cursor = db.cursor()
                if oldtable:
                    create_sql = "create table {new_table} as select * from {oldtable}".format(new_table=newtable,oldtable=oldtable)
                    cursor.execute(create_sql)
                else:
                    create_sql = "create table {new_table} (predictionResult varchar(255))".format(new_table=newtable)
                    cursor.execute(create_sql)
                db.commit()
                cursor.close()
                db.close()
            return True
        except Exception as e:
            log.error("创建表失败",traceback.format_exc())
            return False
    #api生成新表名
    def getTableName(self, newtable):
        """
        创建预测结果表
        :param newtable：预测结果的表名
        :param table：传入表的表名
        :param json：传入的模型数据源信息
        :return:状态信息
        """
        try:
            tableName=newtable
            if self.dbtype == "mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                cursor = db.cursor(DictCursor)
                cursor.execute("SET NAMES UTF8")
                data_sql="select *  from information_schema.TABLES t where t.TABLE_SCHEMA ='{db}' and t.TABLE_NAME ='{tableName}'".format(db=self.db,tableName=newtable)
                cursor.execute(data_sql)
                olddata = cursor.fetchall()
                i=0
                while True:
                    if olddata:
                        tableName = newtable + "_" + str(i)
                        data_sql = "select * from information_schema.TABLES t where t.TABLE_SCHEMA ='{db}' and t.TABLE_NAME ='{tableName}'".format(db=self.db, tableName=tableName)
                        cursor.execute(data_sql)
                        olddata = cursor.fetchall()
                        i=i+1
                    else:
                        break
                cursor.close()
                db.close()
            elif self.dbtype == "mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                cursor = db.cursor()
                data_sql = "select * from sys.tables where name = \'{tableName}\' and type = \'u\'".format(db=self.db, tableName=tableName)
                cursor.execute(data_sql)
                olddata = cursor.fetchall()
                i = 0
                while True:
                    if olddata:
                        tableName = newtable + "_" + str(i)
                        data_sql = "select * from sys.tables where name = \'{tableName}\' and type = \'u\'".format(db=self.db, tableName=tableName)
                        cursor.execute(data_sql)
                        olddata = cursor.fetchall()
                        i = i + 1
                    else:
                        break
                db.commit()
                cursor.close()
                db.close()
            elif self.dbtype == "oracle":
                db = cx_Oracle.connect(self.user, self.pwd, self.host + ':' + str(self.port) + '/' + self.db)
                cursor = db.cursor()
                data_sql = "select * from user_tables t where table_name= upper(\'{tableName}\')".format(db=self.db, tableName=tableName)
                cursor.execute(data_sql)
                olddata = cursor.fetchall()
                i = 0
                while True:
                    if olddata:
                        tableName = newtable + "_" + str(i)
                        data_sql = "select * from user_tables t where table_name= upper(\'{tableName}\')".format(db=self.db, tableName=tableName)
                        cursor.execute(data_sql)
                        olddata = cursor.fetchall()
                        i = i + 1
                    else:
                        break
                db.commit()
                cursor.close()
                db.close()
            return tableName
        except Exception as e:
            traceback.format_exc()
            log.error("生成新表名失败",traceback.format_exc())
            return ""
    # api获取模型
    def api_read_model(self, Id, model_path=False):
        """
        读取模型
        :param Id：待获取的模型的Id
        :param json：传入的模型数据源信息
        :return:状态信息
        """
        try:
            if self.dbtype not in self.SQL_DICT.keys():
                raise TypeError("wrong database type")
            """检查是否支持输入的数据库类型"""
            if self.dbtype == "mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                if model_path:
                    sql_read = "SELECT model_pkl FROM {table}  WHERE id='{Id}'".format(
                        table="model_publish", Id=Id)
                else:
                    sql_read = "SELECT model_pkl FROM {table}  WHERE id='{Id}'".format(
                        table="model_publish", Id=Id)
                cursor = db.cursor(DictCursor)
                cursor.execute("SET NAMES UTF8")
                print(sql_read)
                cursor.execute(sql_read)

                model_dict = cursor.fetchall()
                if model_path:
                    model = model_dict[0].get("model_pkl")
                else:
                    model = model_dict[0].get("model_pkl")
                db.commit()
                cursor.close()
                db.close()
            elif self.dbtype == "mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                if model_path:
                    sql_read = "SELECT model_pkl FROM {table}  WHERE id='{Id}'".format(table="model_publish", Id=Id)
                else:
                    sql_read = "SELECT model_pkl FROM {table}  WHERE id='{Id}'".format(table="model_publish", Id=Id)
                cursor = db.cursor()
                cursor.execute(sql_read)

                model_dict = cursor.fetchall()
                if model_path:
                    model = model_dict[0][0]
                else:
                    model = model_dict[0][0]
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "oracle":
                db = cx_Oracle.connect(self.user, self.pwd, self.host + ':' + str(self.port) + '/' + self.db)
                if model_path:
                    sql_read = "SELECT model_pkl FROM {table}  WHERE id='{Id}'".format(
                        table="model_publish", Id=Id)
                else:
                    sql_read = "SELECT model_pkl FROM {table}  WHERE id='{Id}'".format(
                        table="model_publish", Id=Id)
                cursor = db.cursor()
                cursor.execute(sql_read)
                model_dict = cursor.fetchall()
                if model_path:
                    model = model_dict[0][0].read()
                else:
                    model = model_dict[0][0].read()
                db.commit()
                cursor.close()
                db.close()
            return model
        except Exception as e:
            log.error("未获取到模型", traceback.format_exc())
            return False

    #获取cmeans的字段
    def getcmeansfields(self, Id, model_path=False):
        """
        读取模型
        :param Id：待获取的模型的Id
        :param json：传入的模型数据源信息
        :return:状态信息
        """
        features = np.array([])
        try:
            if self.dbtype == "mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                if model_path:
                    sql_read = "SELECT request_para FROM {table}  WHERE id='{Id}'".format(
                        table="model_publish", Id=Id)
                else:
                    sql_read = "SELECT request_para FROM {table}  WHERE id='{Id}'".format(
                        table="model_publish", Id=Id)
                cursor = db.cursor(DictCursor)
                cursor.execute("SET NAMES UTF8")
                print(sql_read)
                cursor.execute(sql_read)

                model_dict = cursor.fetchall()
                if model_path:
                    model = model_dict[0].get("request_para")
                else:
                    model = model_dict[0].get("request_para")
                if model:
                    requestdata = ast.literal_eval(model)
                    if requestdata["algType"] == "CmeansTrain":
                        features = np.array(requestdata["dataColumns"])
                db.commit()
                cursor.close()
                db.close()
            elif self.dbtype == "mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                if model_path:
                    sql_read = "SELECT request_para FROM {table}  WHERE id='{Id}'".format(table="model_publish", Id=Id)
                else:
                    sql_read = "SELECT request_para FROM {table}  WHERE id='{Id}'".format(table="model_publish", Id=Id)
                cursor = db.cursor()
                cursor.execute(sql_read)

                model_dict = cursor.fetchall()
                if model_path:
                    model = model_dict[0][0]
                else:
                    model = model_dict[0][0]
                if model:
                    requestdata = ast.literal_eval(model)
                    if requestdata["algType"] == "CmeansTrain":
                        features = np.array(requestdata["dataColumns"])
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "oracle":
                db = cx_Oracle.connect(self.user, self.pwd, self.host + ':' + str(self.port) + '/' + self.db)
                if model_path:
                    sql_read = "SELECT request_para FROM {table}  WHERE id='{Id}'".format(
                        table="model_publish", Id=Id)
                else:
                    sql_read = "SELECT request_para FROM {table}  WHERE id='{Id}'".format(
                        table="model_publish", Id=Id)
                cursor = db.cursor()
                cursor.execute(sql_read)
                model_dict = cursor.fetchall()
                if model_path:
                    model = model_dict[0][0].read()
                else:
                    model = model_dict[0][0].read()
                if model:
                    requestdata = ast.literal_eval(model)
                    if requestdata["algType"] == "CmeansTrain":
                        features = np.array(requestdata["dataColumns"])
                db.commit()
                cursor.close()
                db.close()
            return features
        except Exception as e:
            log.error("未获取到字段", traceback.format_exc())
            return features

    def write_api_all_model(self, json, importantce, model_pmml=None, model_pkl=None, model_h5=None, pmml=True, path=False):
        """
        写入模型记录表，对于pmml模型，同时向数据库中写入pmml和pkl模型
        :param json：传入的json指令
        :param path: 是否向数据库中写入文件路径
        :return:
        此函数可进行完善
        """
        try:
            id = json["id"]
            model_info = json["modelName"]
            del json["reviewData"]
            # 查询入参是否包含"dataDBInfo"
            if self.dbtype == "mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd,
                                     database=self.db, charset="utf8")

                createTime = time.strftime("%Y%m%d%H%M%S", time.localtime())
                modelId = json["inputTable"]

                request_para = js.dumps(json, ensure_ascii=False)
                if path:
                    write_sql = "INSERT INTO {table} (id,model_id,model_pkl,create_time,request_para,model_info) values (%s, %s, _binary %s, %s, %s, %s)".format(
                        table="model_publish")
                    model = model_h5
                elif pmml:  # 如果存在模型有pmml,则将pmml与pkl同时存进数据库
                    write_sql = \
                        "INSERT INTO {table} " \
                        "(id,model_id,model_pmml,model_pkl,create_time,request_para,model_info) values " \
                        "(%s, %s, %s, _binary %s, %s, %s, %s)".format(
                            table="model_publish")

                    file = codecs.open(model_pmml, "r", "utf-8")
                    model_pmml = file.read()
                    file.close()
                    model_pkl = pickle.dumps(model_pkl)
                else:
                    write_sql = "INSERT INTO {table} (id,model_id, model_pkl,create_time,request_para,model_info) values (%s, %s, _binary %s, %s, %s, %s)".format(
                        table="model_publish")
                    model = pickle.dumps(model_pkl)
                    # model=str(model)
                cursor = db.cursor()
                cursor.execute("SET NAMES UTF8")
                cursor.execute(
                    "DELETE FROM  {table} WHERE model_info='{model_info}'".format(table="model_publish", model_info=model_info))
                if not pmml:
                    cursor.execute(write_sql, (id, modelId, model, createTime, request_para, model_info))
                    log.info("pkl模型写入成功")
                else:
                    cursor.execute(write_sql, (id, modelId, model_pmml, model_pkl, createTime, request_para,model_info))
                    log.info("pmml模型和pkl模型写入数据库成功")
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "mssql" or self.dbtype == 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd,
                                     database=self.db, charset="utf8")
                createTime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                modelId = json["inputTable"]

                request_para = js.dumps(json, ensure_ascii=False)
                if path:
                    write_sql = "INSERT INTO {table} (id, model_id,model_pkl,create_time,request_para,model_info) values (%s, %s, %s, %s, %s,%s)".format(
                        table="model_publish")
                    model = model_h5

                elif pmml:
                    write_sql = "INSERT INTO {table} (id, model_id, model_pmml, model_pkl,create_time,request_para,model_info) " \
                                "values (%s, %s, %s, %s, %s, %s, %s)".format(
                        table="model_publish")
                    file = codecs.open(model_pmml, "r", "utf-8")
                    model_pmml = file.read()
                    file.close()
                    model_pkl = pickle.dumps(model_pkl)

                else:
                    write_sql = "INSERT INTO {table} (id,model_id,model_pkl,create_time,request_para,model_info) values (%s, %s, %s, %s, %s, %s)".format(
                        table="model_publish")
                    model = pickle.dumps(model_pkl)

                cursor = db.cursor()
                cursor.execute(
                    "DELETE FROM  {table} WHERE model_info='{model_info}'".format(table="model_publish", model_info=model_info))
                if not pmml:
                    cursor.execute(write_sql, (id, modelId, model, createTime, request_para, model_info))
                else:
                    cursor.execute(write_sql, (id,modelId, model_pmml, model_pkl, createTime,request_para, model_info))

                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "oracle":
                db = cx_Oracle.connect(self.user, self.pwd, self.host + ':' + str(self.port) + '/' + self.db)
                createTime = time.strftime("%Y%m%d%H%M%S", time.localtime())
                modelId = json["inputTable"]

                request_para = js.dumps(json, ensure_ascii=False)
                if path:
                    write_sql = "INSERT INTO {table} (id,model_id,model_pkl,create_time,request_para,model_info) values (:1, :2, :3, to_date(:4,'yyyymmddhh24miss'), :5, :6)".format(
                        table="model_publish")
                    model = model_h5

                elif pmml:
                    write_sql = "INSERT INTO {table} (id,model_id,model_pmml,model_pkl,create_time,request_para,model_info) values (:1, :2, :3, :4, to_date(:5,'yyyymmddhh24miss'), :6, :7)".format(
                        table="model_publish")
                    file = codecs.open(model_pmml, "r", "utf-8")
                    model_pmml = file.read()
                    file.close()
                    model_pkl = pickle.dumps(model_pkl)
                else:
                    write_sql = "INSERT INTO {table} (id,model_id,model_pkl,create_time, request_para,model_info) values (:1, :2, :3, to_date(:4,'yyyymmddhh24miss'), :5, :6)".format(
                        table="model_publish")
                    model = pickle.dumps(model_pkl)
                cursor = db.cursor()
                cursor.execute(
                    "DELETE FROM  {table} WHERE model_info='{model_info}'".format(table="model_publish", model_info=model_info))
                if not pmml:
                    cursor.execute(write_sql, (id,modelId, model, createTime, request_para,model_info))
                else:
                    cursor.execute(write_sql, (id,modelId, model_pmml, model_pkl, createTime, request_para,model_info))

                db.commit()
                cursor.close()
                db.close()
            return "success"

        except Exception as e:
            traceback.print_exc()
            log.error("模型写入数据库失败")
            return "Error:模型保存失败"

    def write_api_model(self, json, importantce, model_file, pmml=True, path=False):
        """
        写入模型记录表,一次只写一个模型
        :param json：传入的json指令
        :return:
        此函数可进行完善
        """
        try:
            id = json["id"]
            model_info = json["modelName"]
            del json["reviewData"]
            # 查询入参是否包含"dataDBInfo"
            if self.dbtype == "mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd,
                                     database=self.db, charset="utf8")

                createTime = time.strftime("%Y%m%d%H%M%S", time.localtime())
                modelId = json["inputTable"]
                request_para = js.dumps(json, ensure_ascii=False)
                if path:
                    write_sql = "INSERT INTO {table} (id,model_id,model_pkl,create_time,request_para,model_info) values (%s, %s, %s, %s, %s, %s)".format(
                        table="model_publish")
                    model = pickle.dumps(model_file)

                elif pmml:  # 如果存在模型有pmml,则将pmml与pkl同时存进数据库
                    write_sql = "INSERT INTO {table} (id,model_id,model_pmml,create_time,request_para,model_info) values (%s, %s, %s, %s, %s, %s)".format(
                        table="model_publish")
                    file = codecs.open(model_file, "r", "utf-8")
                    model = file.read()
                    file.close()

                else:
                    write_sql = "INSERT INTO {table} (id,model_id,model_pkl,create_time,request_para,model_info) values (%s, %s, %s, %s, %s, %s)".format(
                        table="model_publish")
                    model = pickle.dumps(model_file)
                    # model=str(model)

                cursor = db.cursor()
                cursor.execute("SET NAMES UTF8")
                cursor.execute("DELETE FROM  {table} WHERE model_info='{model_info}'".format(table="model_publish", model_info=model_info))
                cursor.execute(write_sql, (id, modelId, model, createTime, request_para, model_info))
                # cursor.execute("SELECT * FROM {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                # model =cursor.fetchall()
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "mssql" or self.dbtype == 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd,
                                     database=self.db, charset="utf8")
                createTime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                modelId = json["inputTable"]
                # feature_info = js.dumps(importantce)
                request_para = js.dumps(json, ensure_ascii=False)
                if path:
                    write_sql = "INSERT INTO {table} (id,model_id,model_pkl,create_time,request_para,model_info) values (%s, %s, %s, %s, %s, %s)".format(
                        table="model_publish")
                    model = pickle.dumps(model_file)
                elif pmml:
                    write_sql = "INSERT INTO {table} (id,model_id,model_pmml,create_time,request_para,model_info) values (%s, %s, %s, %s, %s, %s)".format(
                        table="model_publish")
                    file = codecs.open(model_file, "r", "utf-8")
                    model = file.read()
                    file.close()
                else:
                    write_sql = "INSERT INTO {table} (id,model_id,model_pkl,create_time,request_para,model_info) values (%s, %s, %s, %s, %s, %s)".format(
                        table="model_publish")
                    model = pickle.dumps(model_file)
                    # model=str(model)
                cursor = db.cursor()
                cursor.execute("DELETE FROM  {table} WHERE model_info='{model_info}'".format(table="model_publish", model_info=model_info))
                cursor.execute(write_sql, (id, modelId, model, createTime, request_para, model_info))
                # cursor.execute("SELECT * FROM {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                # model =cursor.fetchall()
                db.commit()
                cursor.close()
                db.close()
            elif self.dbtype == "oracle":
                # if  self.user=="sys":
                #     db =cx_Oracle.connect(self.user, self.pwd,self.host+':'+str(self.port)+'/'+self.db,mode=cx_Oracle.SYSDBA)
                # else:
                db = cx_Oracle.connect(self.user, self.pwd, self.host + ':' + str(self.port) + '/' + self.db)

                createTime = time.strftime("%Y%m%d%H%M%S", time.localtime())
                modelId = json["inputTable"]
                # feature_info = js.dumps(importantce)
                request_para = js.dumps(json, ensure_ascii=False)
                if path:
                    write_sql = "INSERT INTO {table} (id,model_id,model_pkl,create_time,request_para,model_info) values (:1, :2, :3, to_date(:4,'yyyymmddhh24miss'),:5, :6)".format(
                        table="model_publish")
                    model = pickle.dumps(model_file)

                elif pmml:

                    write_sql = "INSERT INTO {table} (id,model_id,model_pmml,create_time,request_para,model_info) values (:1, :2, :3, to_date(:4,'yyyymmddhh24miss'), :5, :6)".format(
                        table="model_publish")
                    file = codecs.open(model_file, "r", "utf-8")
                    model = file.read()
                    file.close()


                else:
                    write_sql = "INSERT INTO {table} (id,model_id,model_pkl,create_time,request_para,model_info) values (:1, :2, :3, to_date(:4,'yyyymmddhh24miss'), :5, :6)".format(
                        table="model_publish")
                    model = pickle.dumps(model_file)
                    # model=str(model)
                cursor = db.cursor()

                # cursor.execute("SET NAMES UTF8")
                cursor.execute("DELETE FROM  {table} WHERE model_info='{model_info}'".format(table="model_publish", model_info=model_info))
                cursor.execute(write_sql, (id, modelId, model, createTime, request_para, model_info))
                # cursor.execute("SELECT * FROM {table} WHERE model_id='{modelId}'".format(table="model_info",modelId=modelId))
                # model =cursor.fetchall()
                db.commit()
                cursor.close()
                db.close()

            return "success"
        except Exception as e:
            return "Error:模型保存失败"

    def create_table_model_publish(self):
        """
        api训练初始化建表model_publish
        :return:状态信息
        """
        try:
            if self.dbtype == "mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                cursor = db.cursor(DictCursor)
                cursor.execute("SET NAMES UTF8")
                create_sql = "create table model_publish(id varchar(100),model_info varchar(100),model_id varchar(100),model_pmml longtext,create_time datetime,feature_info text,request_para text,model_accr text,model_pkl longblob)"
                cursor.execute(create_sql)
                db.commit()
                cursor.close()
                db.close()
            elif self.dbtype == "mssql" or self.dbtype== 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
                cursor = db.cursor()
                create_sql = "create table model_publish(id varchar(100),model_info varchar(100),model_id varchar(100),model_pmml text,create_time datetime,feature_info text,request_para text,model_accr text,model_pkl varbinary(max))"
                cursor.execute(create_sql)
                db.commit()
                cursor.close()
                db.close()

            elif self.dbtype == "oracle":
                db = cx_Oracle.connect(self.user, self.pwd, self.host + ':' + str(self.port) + '/' + self.db)
                cursor = db.cursor()
                create_sql = "CREATE TABLE MODEL_PUBLISH(ID VARCHAR2(100), MODEL_INFO VARCHAR2(100),MODEL_ID VARCHAR2(100),MODEL_PMML CLOB,CREATE_TIME TIMESTAMP(6),FEATURE_INFO CLOB,REQUEST_PARA CLOB,MODEL_ACCR CLOB, MODEL_PKL BLOB)"
                cursor.execute(create_sql)
                db.commit()
                cursor.close()
                db.close()
            return True
        except Exception as e:
            log.error("创建模型发布表失败",traceback.format_exc())
            return False

    def check_modelName_isExist(self,modelName=None):
        """
        检查模型名称是否存在
        :return:状态信息
        """
        isExist=True
        try:
            if self.dbtype == "mysql":
                db = pymysql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd,
                                     database=self.db, charset="utf8")
                cursor = db.cursor(DictCursor)
                cursor.execute("SET NAMES UTF8")
                data_sql = "select count(*) as num from model_publish  where model_info='{modelName}'".format(modelName=modelName)
                cursor.execute(data_sql)
                count = cursor.fetchall()
                if int(count[0]['num']) < 1:
                    isExist=False
                cursor.close()
                db.close()
            elif self.dbtype == "mssql" or self.dbtype == 'mssqlnative':
                db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd,
                                     database=self.db, charset="utf8")
                cursor = db.cursor()
                data_sql = "select count(*) as num from model_publish where model_info ='{modelName}'".format(modelName=modelName)
                cursor.execute(data_sql)
                count = cursor.fetchall()
                if int(count[0][0]) < 1:
                    isExist=False
                cursor.close()
                db.close()
            elif self.dbtype == "oracle":
                db = cx_Oracle.connect(self.user, self.pwd, self.host + ':' + str(self.port) + '/' + self.db)
                cursor = db.cursor()
                data_sql = "select count(*) as num from model_publish where model_info = '{modelName}'".format(modelName=modelName)
                cursor.execute(data_sql)
                count = cursor.fetchall()
                if int(count[0][0]) < 1:
                    isExist=False
                cursor.close()
                db.close()
            return isExist
        except Exception as e:
            traceback.format_exc()
            log.error("查询模型名称失败", traceback.format_exc())
            return False


    def read_data_type(self, table):
        """
        从数据库中获取数据
        :param table:
        :return:
        """
        types=pd.DataFrame()
        if self.dbtype=="mssql" or self.dbtype== 'mssqlnative':
            db = pymssql.connect(host=self.host, port=int(self.port), user=self.user, password=self.pwd, database=self.db, charset="utf8")
            cursor = db.cursor()
            col_type="select a.name as [column], b.name as type from syscolumns a, systypes b where a.id = object_id('{table}') and a.xtype = b.xtype".format(table=table)
            cursor.execute(col_type)
            types = cursor.fetchall()
            db.commit()
            cursor.close()
            db.close()
        return types
        # except Exception as e:
        #     t = str(type(e))
        #     t = t.split("'")[-2]
        #     e = str(e).replace('"', "'")
        #     raise ValueError('failed,{t}: {e}'.format(t=t, e=e))

def datasplit(data,dataColumns):
    def numsplit(string):
        string=string.replace('(','').replace(')','')
        num=string.split(',')
        num=list(map(float, num))
        return num
    if 'processResult' in dataColumns:
        pcadata=data['processResult']
        pcadata=pd.DataFrame(map(numsplit,pcadata))
        data=data.drop('processResult',axis=1)
        dataColumns.remove('processResult')
        pcaColumns=[]
        for i in range(pcadata.shape[1]):
            pcaColumns.append('processResult'+str(i))
            dataColumns.append('processResult'+str(i))
        pcadata.columns=pcaColumns
        data=pd.concat([data, pcadata], axis=1)

    return data,dataColumns





if __name__ == "__main__":
    # jdata={"labelColumns":["Height"],"dataColumns":["Length"],"reviewData":"1","modelParams":{"increasing":"true"},"modelId":"m_0276cb555c25a185c056b9cd5285c0d5","inputTable":"t_0276cb555c25a185c0","dataDBInfo":{"passWord":"123456","port":"1521","host":"10.24.12.94","dbType":"ORACLE","dataBaseName":"ORCL","userName":"dog"},"id":"33838","modelDBInfo":{"passWord":"123456","port":"1521","host":"10.24.12.94","dbType":"ORACLE","dataBaseName":"ORCL","userName":"dog"},"algType":"IsotonicRTrain"}
    jdata = {"labelColumns":["Height"],"dataColumns":["Length"],"reviewData":"1","modelParams":{"increasing":"true"},"modelId":"m_0276cb555c25a185c056b9cd5285c0d5","inputTable":"t_0276cb555c25a185c0","dataDBInfo":{"passWord":"Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=","port":"1521","host":"10.24.12.94","dbType":"ORACLE","dataBaseName":"ORCL","userName":"dog"},"id":"33838","modelDBInfo":{"passWord":"Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=","port":"1521","host":"10.24.12.94","dbType":"ORACLE","dataBaseName":"ORCL","userName":"dog"},"algType":"IsotonicRTrain"}
    data_SQL = SQL(**jdata["dataDBInfo"])
    print(data_SQL.pwd)


    # data_cols = list(jdata['dataColumns'])
    # data_cols.extend(list(jdata['labelColumns']))
    # data=data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,reviewData=jdata.get("reviewData","0"))